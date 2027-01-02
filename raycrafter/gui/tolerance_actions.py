"""The window's side of Analyse > Tolerance analysis (#252).

A small dialog shows the design's tolerance set (the mounting tolerances, by hand or by kind of
mount, which gap to shim, the wavelengths judged, how many builds to simulate) and runs the analysis. The analysis
takes minutes, so it runs in a worker process (``raycrafter.report.tolerance_process``) on a
copy of the design, driven from a Python thread that only waits for it; its progress comes back
to the window through a Qt signal, to a progress dialog that can cancel it. The tolerance set
is part of the design, so changes made in the dialog are saved with it and can be undone.

**The report.** It is saved beside the design file as ``<design>_tolerance_YYMMDD_HHMM.html``
(the time the run started; ``report_path``), or in a temporary folder for a design never
saved. It opens in the web browser as soon as its first page is written, after the quick
analyses and the first builds of the Monte Carlo, and reloads itself as the worker rewrites it
(``tolerance_process``). A run that is cancelled leaves the page it had got to, marked as
stopped. Analyse > Saved tolerance reports lists the design's earlier ones, newest first
(``saved_reports``, ``fill_saved_reports_menu``); it is greyed out while there are none. One
reopened from there is what the agents then read (``reopen``, #296), from the numbers in its
page (``raycrafter.report.tolerance_data``).
"""

from __future__ import annotations

import math
import tempfile
import threading
import webbrowser
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from PyQt6.QtCore import QObject, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QWidget,
)

from raycrafter.control.tolerance_report_view import OpenToleranceReport, ReportSnapshot
from raycrafter.core import return_pass
from raycrafter.core.assembly_errors import bodies, sealed_bodies
from raycrafter.core.bench_tolerances import LIGHT, PARALLEL, judged_by, starting_errors
from raycrafter.core.collection_build_errors import FIXED, BuildErrors
from raycrafter.core.mount_presets import MOUNT_PRESETS, matching_mount
from raycrafter.core.own_focus import (
    IGNORE_CURVATURE,
    IGNORE_CURVATURE_TIP,
    ignores_field_curvature,
)
from raycrafter.core.state import PlacedLens, state_to_dict
from raycrafter.core.tolerance_set import MAX_MONTE_CARLO_BUILDS
from raycrafter.core.tolerances import (
    NOT_APPLICABLE_BASES,
    compensator_gap_indices,
    has_aligned_mirrors,
    is_objective,
    return_mirror_tolerances,
    source_name,
    source_tolerances,
)
from raycrafter.core.tolerancing import default_wavelength_nm, tolerancing_unavailable_reason
from raycrafter.gui import style
from raycrafter.gui.bar_controls import drop_down, number_box
from raycrafter.gui.light_tolerance_dialog import LightToleranceDialog
from raycrafter.gui.scrolling_dialog import ScrollingDialog, form_between
from raycrafter.report.bench_tolerance import FEWEST_BUILDS
from raycrafter.report.tolerance_data import read_data
from raycrafter.report.tolerance_process import ToleranceProcess, write_page
from raycrafter.report.tolerance_summary import stopped_page

if TYPE_CHECKING:
    from raycrafter.core.model import OpticalModel
    from raycrafter.core.state import OpticalState
    from raycrafter.gui.main_window import MainWindow

BOX_WIDTH_PX = 96
SHIM_WIDTH_PX = 300
MOUNT_WIDTH_PX = 260
OWN_VALUES = "Your own values"  # in the mount drop-down when the boxes hold no mount's numbers
OWN_VALUES_HINT = "Choose a mount to put its values back."
# The compensator drop-down's data: these two, or the element index of the gap to shim,
AUTO_PICK = "auto"
REFOCUS_ONLY = "refocus"
# or this, for a choice the list cannot make (several gaps, from a script).
SCRIPT_GAPS = "script"
MOST_WAVELENGTHS_NAMED = 4  # more are given as how many, from which to which
PROGRESS_STEPS = 1000
STATUS_MESSAGE_MS = 8000
REPORT_SUFFIX = "_tolerance_"  # in a report's file name, between the design's and the time
REPORT_TIME_FORMAT = "%y%m%d_%H%M"
UNSAVED_STEM = "design"  # a report's name begins with this for a design never saved


def wavelengths_text(wavelengths_nm: list[float]) -> str:
    """Wavelengths in words, e.g. "488, 555 and 640 nm", or "7 from 450 to 700 nm" for many."""
    ordered = sorted(wavelengths_nm)
    if len(ordered) > MOST_WAVELENGTHS_NAMED:
        return f"{len(ordered)} from {ordered[0]:g} to {ordered[-1]:g} nm"
    *others, last = [f"{value:g}" for value in ordered]
    return f"{', '.join(others)} and {last} nm" if others else f"{last} nm"


def wavelength_choices(state: OpticalState) -> list[tuple[str, list[float]]]:
    """What the dialog offers to judge the builds at, as text and ``ToleranceSet.wavelengths_nm``:
    the default (the largest field's wavelength), the design's own together if it has several, and
    the saved ones if they are neither."""
    default_nm = default_wavelength_nm(state)
    saved_nm = state.tolerances.wavelengths_nm

    def as_saved(offered: list[float], wavelengths_nm: list[float]) -> list[float]:
        return list(saved_nm) if set(saved_nm) == set(wavelengths_nm) else offered

    choices = [(f"{default_nm:g} nm, the largest field's", as_saved([], [default_nm]))]
    # The default first: the effects other than the image quality are measured at the first.
    others_nm = sorted({light.wavelength_nm for light in state.fields} - {default_nm})
    if others_nm:
        own_nm = [default_nm, *others_nm]
        choices.append((f"{wavelengths_text(own_nm)} together", as_saved(own_nm, own_nm)))
    if saved_nm and all(set(saved_nm) != set(offered) for _text, offered in choices):
        choices.append((f"{wavelengths_text(saved_nm)} (saved with the design)", list(saved_nm)))
    return choices


def report_time(path: Path) -> datetime | None:
    """When the run of a report saved by ``report_path`` started, from its name; None for a
    file not named so."""
    _design, _suffix, stamp = path.stem.rpartition(REPORT_SUFFIX)
    try:
        return datetime.strptime(stamp, REPORT_TIME_FORMAT) if _suffix else None
    except ValueError:
        return None


def report_path(project_path: Path | None, folder_for_unsaved: Path, when: datetime) -> Path:
    """Where a tolerance report is saved: beside the design file, named after it and the time
    the run started (e.g. ``scan_lens_tolerance_261204_1530.html``); for a design never saved,
    in ``folder_for_unsaved`` as ``design_tolerance_...``."""
    stem = project_path.stem if project_path is not None else UNSAVED_STEM
    folder = project_path.parent if project_path is not None else folder_for_unsaved
    return folder / f"{stem}{REPORT_SUFFIX}{when.strftime(REPORT_TIME_FORMAT)}.html"


class ToleranceDialog(ScrollingDialog):
    """Shows the design's tolerance set and lets the user change it before a run.

    Parameters
    ----------
    parent : QWidget or None
        The window the dialog belongs to.
    model : OpticalModel
        The design, whose tolerance set the boxes start from.
    is_parallel : bool
        True for a beam expander: its spacing is set in every build, for all of its colours.
    """

    def __init__(
        self, parent: QWidget | None, model: OpticalModel, is_parallel: bool = False
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Tolerance analysis")
        tolerances = model.state.tolerances
        # The kind of mount (#259) fills the three boxes below it; it shows ``OWN_VALUES``, which
        # cannot be chosen, whenever their values are no mount's.
        self.mount = drop_down(MOUNT_WIDTH_PX)
        for preset in MOUNT_PRESETS.values():
            self.mount.addItem(preset.name, preset.key)
        self.mount.setPlaceholderText(OWN_VALUES)  # what no choice (index -1) shows
        self.mount.setToolTip(
            "How the lenses are held. A saved design keeps the numbers it was saved with. From "
            "RayCrafter 0.1.8 or earlier they may be those of no choice here, as these have changed"
        )
        self.mount_support = QLabel()
        self.mount_support.setObjectName("hintLabel")
        self.mount_support.ensurePolished()
        lines = [OWN_VALUES_HINT, *(preset.support_summary for preset in MOUNT_PRESETS.values())]
        metrics = self.mount_support.fontMetrics()  # room for the longest, so that nothing moves
        self.mount_support.setMinimumWidth(max(map(metrics.horizontalAdvance, lines)) + 4)
        self.decentre = number_box(BOX_WIDTH_PX, (0.0, 5000.0), 0, " µm")
        self.decentre.setValue(tolerances.decentre_mm * 1000.0)
        self.decentre.setToolTip("The most each lens or mirror may be out of its place")
        self.tilt = number_box(BOX_WIDTH_PX, (0.0, 600.0), 1, " ′")
        self.tilt.setValue(tolerances.tilt_deg * 60.0)
        self.tilt.setToolTip(
            "The most each lens may be tipped in its holder, in arcminutes (1′ = 1/60°)"
        )
        self.gap = number_box(BOX_WIDTH_PX, (0.0, 10.0), 3, " mm")
        self.gap.setValue(tolerances.gap_mm)
        self.gap.setToolTip(
            "The most each spacing may be longer or shorter than designed (spacer tubes, "
            "retaining rings, a cage's rods)"
        )
        self._show_matching_mount()
        self.mount.currentIndexChanged.connect(self._fill_in_mount)
        for box in (self.decentre, self.tilt, self.gap):
            box.valueChanged.connect(self._show_matching_mount)
        # The source's placing (#254); a box whose tolerance means nothing here is disabled,
        # with the reason as its tooltip (``tolerances.source_tolerances``).
        source = source_name(model.state)
        meaning = source_tolerances(model.state)
        self.source_decentre = number_box(BOX_WIDTH_PX, (0.0, 5000.0), 0, " µm")
        self.source_decentre.setValue(tolerances.source_decentre_mm * 1000.0)
        self.source_tilt = number_box(BOX_WIDTH_PX, (0.0, 600.0), 1, " ′")
        self.source_tilt.setValue(tolerances.source_tilt_deg * 60.0)
        self.source_gap = number_box(BOX_WIDTH_PX, (0.0, 50.0), 2, " mm")
        self.source_gap.setValue(tolerances.source_gap_mm)
        for box, name, tip in (
            (self.source_decentre, "decentre_mm", "How far it may be off the axis"),
            (self.source_tilt, "tilt_deg", "How far it may be turned, in arcminutes"),
            (
                self.source_gap,
                "gap_mm",
                "How much too long or short its distance to the first lens may be",
            ),
        ):
            explained = meaning.basis[name]
            box.setEnabled(explained not in NOT_APPLICABLE_BASES)
            box.setToolTip(f"{tip} ({explained})")
        # An objective has a mount of its own (#611): shown only for a design that has one
        self.objective: QDoubleSpinBox | None = None
        if any(
            isinstance(each, PlacedLens) and is_objective(each) for each in model.state.elements
        ):
            self.objective = number_box(BOX_WIDTH_PX, (0.0, 5000.0), 0, " µm")
            self.objective.setValue(tolerances.objective_decentre_mm * 1000.0)
            self.objective.setToolTip(
                "How far your objective may be off the axis, in its own mount"
            )
        # Shown only for a design with an assembly of lenses that the user put together
        self.assemblies: QComboBox | None = None
        if len(bodies(model.state)) > len(sealed_bodies(model.state)):
            self.assemblies = drop_down(MOUNT_WIDTH_PX)
            self.assemblies.addItem("Each lens is off on its own", False)
            self.assemblies.addItem("Each assembly is off as one body", True)
            self.assemblies.setCurrentIndex(int(tolerances.assemblies_as_one))
            self.assemblies.setToolTip(
                "As one body: a scan lens in one tube, say. The tube is off by the numbers above, and "
                "its lenses against each other only by those of machined holders"
            )
        # The mirror that sends the light back (#588), shown only for a design that has one
        mirror = return_mirror_tolerances(model.state)
        self.return_mirror_tilt: QDoubleSpinBox | None = None
        if mirror is not None:
            self.return_mirror_tilt = number_box(BOX_WIDTH_PX, (0.0, 600.0), 1, " ′")
            self.return_mirror_tilt.setValue(mirror.tilt_deg * 60.0)
            self.return_mirror_tilt.setToolTip(
                "How far the mirror that sends the light back may be turned, in "
                f"arcminutes ({mirror.basis['tilt_deg']})"
            )
        # What each alignment leaves of the mirrors' angles (#642), for a design with mirrors
        self.mirror_coarse: QDoubleSpinBox | None = None
        self.mirror_fine: QDoubleSpinBox | None = None
        self.saved_fine_deg = tolerances.mirror_fine_tilt_deg
        if has_aligned_mirrors(model.state):
            self.mirror_coarse = number_box(BOX_WIDTH_PX, (0.0, 600.0), 1, " ′")
            self.mirror_coarse.setValue(tolerances.mirror_coarse_tilt_deg * 60.0)
            self.mirror_coarse.setToolTip("Mirror angles left after coarse alignment only")
        if self.mirror_coarse is not None and not is_parallel:  # those have one result
            self.mirror_fine = number_box(BOX_WIDTH_PX, (0.0, 600.0), 1, " ′")
            self.mirror_fine.setValue(tolerances.mirror_fine_tilt_deg * 60.0)
            self.mirror_fine.setToolTip("Mirror angles left after fine alignment")
            self.mirror_fine.setMaximum(self.mirror_coarse.value())
            self.mirror_coarse.valueChanged.connect(self.mirror_fine.setMaximum)
        self.shim = drop_down(SHIM_WIDTH_PX)
        self.shim.addItem("Pick the best gap", AUTO_PICK)
        self.shim.addItem("Refocus only", REFOCUS_ONLY)
        state = model.state
        places = return_pass.layout(state)
        for index in range(len(state.elements) - 1):
            if places is not None and places.first_pass_gap(index) != index:
                continue  # a gap the light has passed before (#588): it is listed already
            names = f"{state.elements[index].name} → {state.elements[index + 1].name}"
            self.shim.addItem(f"Shim {names}", index)
        chosen = compensator_gap_indices(state)
        # A choice the list has no entry for is an entry of its own, kept unless another is picked
        self._script_settings = {
            "compensator_gaps": chosen,
            "auto_pick_gap": tolerances.auto_pick_gap,
        }
        if len(chosen) > 1:
            self.shim.addItem(f"Shim {len(chosen)} gaps (set by a script)", SCRIPT_GAPS)
            self.shim.setCurrentIndex(self.shim.findData(SCRIPT_GAPS))
        elif chosen:
            self.shim.setCurrentIndex(self.shim.findData(chosen[0]))
        elif not tolerances.auto_pick_gap:
            self.shim.setCurrentIndex(self.shim.findData(REFOCUS_ONLY))
        plane = (
            "The image plane (detector or sample)"
            if model.evaluation_z() is None
            else "The evaluation plane (where every build is judged; the image plane stays put)"
        )
        self.shim.setToolTip(
            f"What you will adjust after assembly. {plane} is always "
            'refocused; a gap may also be made adjustable and set for the best image. "Pick the '
            'best gap" tries each against the two focal-length errors that cost most, and uses '
            "one if it helps"
        )
        self.wavelengths = drop_down(SHIM_WIDTH_PX)
        self._wavelength_choices = wavelength_choices(state)
        for text, _wavelengths_nm in self._wavelength_choices:
            self.wavelengths.addItem(text)
        self.wavelengths.setCurrentIndex(
            next(
                (
                    number
                    for number, (_text, offered) in enumerate(self._wavelength_choices)
                    if set(offered) == set(tolerances.wavelengths_nm)
                ),
                0,
            )
        )
        self.wavelengths.setToolTip("The wavelengths every build must be sharp at")
        self.builds = number_box(BOX_WIDTH_PX, (0, MAX_MONTE_CARLO_BUILDS), 0)
        self.builds.setValue(tolerances.monte_carlo_builds)
        self.builds.setToolTip(
            "How many imperfect copies of the design to simulate, every error drawn at random: "
            "about 0.1 to 0.4 s each. The report opens after the first 100 and fills in as more "
            "come. 0 leaves them out, and the build is only estimated."
        )
        self.seed = number_box(BOX_WIDTH_PX, (0, 2**31 - 1), 0)
        self.seed.setValue(tolerances.seed)
        self.seed.setToolTip(
            "Leave it: the same seed simulates the same builds, so a run can be repeated exactly"
        )
        # How the design is judged everywhere (#646), not only here
        self.own_focus = style.check_box(IGNORE_CURVATURE)
        self.own_focus.setChecked(ignores_field_curvature(state))
        self.own_focus.setToolTip(IGNORE_CURVATURE_TIP)
        intro = QLabel(
            "How far off each part may be when it is built. Choose how the lenses are held, or type "
            "your own numbers, then press Run."
        )
        intro.setWordWrap(True)
        note = QLabel(
            "Each lens also has its vendor's manufacturing tolerances (focal length, centre "
            "thickness, wedge), and a cylindrical lens a turn. Mirrors and scanners are taken as "
            "placed as well as the lenses, but for their angles: results are given for coarse and for "
            "fine alignment. Finer may be possible, depending on skill and equipment (e.g. a "
            "wavefront sensor). Set any per part from a script or an AI agent. "
            "The report is saved beside the design file."
        )
        note.setWordWrap(True)
        note.setObjectName("hint")

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        run = buttons.addButton("Run", QDialogButtonBox.ButtonRole.AcceptRole)
        assert run is not None
        run.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QFormLayout()
        layout.addRow("Lenses held in", self.mount)
        layout.addRow("", self.mount_support)
        layout.addRow("Max decentre", self.decentre)
        layout.addRow("Max tilt", self.tilt)
        layout.addRow("Max gap error", self.gap)
        if self.objective is not None:
            layout.addRow("Objective: max decentre", self.objective)
        if self.assemblies is not None:
            layout.addRow("Assemblies", self.assemblies)
        if self.mirror_coarse is not None:
            layout.addRow("Mirrors, coarse alignment only: max tilt", self.mirror_coarse)
        if self.mirror_fine is not None:
            layout.addRow("Mirrors, fine alignment: max tilt", self.mirror_fine)
        if self.return_mirror_tilt is not None:
            layout.addRow("Return mirror: max tilt", self.return_mirror_tilt)
        layout.addRow(f"{source}: max decentre", self.source_decentre)
        layout.addRow(f"{source}: max tilt", self.source_tilt)
        layout.addRow(f"{source}: max distance error", self.source_gap)
        if is_parallel:  # it is judged by its builds alone
            self.builds.setMinimum(FEWEST_BUILDS)
            self.builds.setToolTip("How many random builds to simulate")
            set_again = QLabel("The spacing of the lenses, until the light leaves parallel")
            set_again.setWordWrap(True)
            layout.addRow("Adjust after assembly", set_again)
        else:
            layout.addRow("Adjust after assembly", self.shim)
            layout.addRow("Wavelength judged", self.wavelengths)
            layout.addRow("Focal plane", self.own_focus)
        layout.addRow("Simulated builds", self.builds)
        layout.addRow("Random seed", self.seed)
        self.lay_out(form_between(intro, layout, note), buttons)

    def _mounting_values(self) -> tuple[float, float, float]:
        """The decentre (mm), tilt (degrees) and gap (mm) in the boxes."""
        return self.decentre.value() / 1000.0, self.tilt.value() / 60.0, self.gap.value()

    def _show_matching_mount(self) -> None:
        """Show the mount whose values are in the boxes, or ``OWN_VALUES``."""
        preset = matching_mount(*self._mounting_values())
        self.mount.blockSignals(True)  # shown, not chosen: the boxes stay as they are
        self.mount.setCurrentIndex(-1 if preset is None else self.mount.findData(preset.key))
        self.mount.blockSignals(False)
        self.mount_support.setText(OWN_VALUES_HINT if preset is None else preset.support_summary)

    def _fill_in_mount(self) -> None:
        """Put the chosen mount's values in the boxes."""
        preset = MOUNT_PRESETS[self.mount.currentData()]
        for box, value in (
            (self.decentre, preset.decentre_mm * 1000.0),
            (self.tilt, preset.tilt_deg * 60.0),
            (self.gap, preset.gap_mm),
        ):
            box.blockSignals(True)  # the three together are the mount's, one by one they are not
            box.setValue(value)
            box.blockSignals(False)
        self.mount_support.setText(preset.support_summary)

    def settings(self) -> dict:
        """The tolerance set chosen, as keywords of ``OpticalModel.set_tolerances``."""
        shim = self.shim.currentData()
        decentre_mm, tilt_deg, gap_mm = self._mounting_values()
        settings = dict(
            decentre_mm=decentre_mm,
            tilt_deg=tilt_deg,
            gap_mm=gap_mm,
            source_decentre_mm=self.source_decentre.value() / 1000.0,
            source_tilt_deg=self.source_tilt.value() / 60.0,
            source_gap_mm=self.source_gap.value(),
            wavelengths_nm=self._wavelength_choices[self.wavelengths.currentIndex()][1],
            monte_carlo_builds=int(self.builds.value()),
            seed=int(self.seed.value()),
        )
        if shim == SCRIPT_GAPS:
            settings |= self._script_settings
        else:
            settings["compensator_gaps"] = [] if shim in (AUTO_PICK, REFOCUS_ONLY) else [int(shim)]
            settings["auto_pick_gap"] = shim == AUTO_PICK
        if self.objective is not None:
            settings["objective_decentre_mm"] = self.objective.value() / 1000.0
        if self.assemblies is not None:
            settings["assemblies_as_one"] = bool(self.assemblies.currentData())
        if self.mirror_coarse is not None:
            coarse_deg = self.mirror_coarse.value() / 60.0
            settings["mirror_coarse_tilt_deg"] = coarse_deg
            if self.mirror_fine is None:  # not asked for here, but never the coarser of the two
                settings["mirror_fine_tilt_deg"] = min(self.saved_fine_deg, coarse_deg)
        if self.mirror_fine is not None:
            settings["mirror_fine_tilt_deg"] = self.mirror_fine.value() / 60.0
        if self.return_mirror_tilt is not None:
            settings["return_mirror_tilt_deg"] = self.return_mirror_tilt.value() / 60.0
        return settings

    @property
    def with_monte_carlo(self) -> bool:
        """False if the user asked for no Monte Carlo (0 builds)."""
        return int(self.builds.value()) > 0


class _Signals(QObject):
    """Carries the analysis thread's news to the window's thread."""

    progress = pyqtSignal(float, str)
    page_written = pyqtSignal(int)  # the report has been (re)written, with this many builds
    finished = pyqtSignal(bool, str)  # whether it ran to the end, and what went wrong if not
    numbers = pyqtSignal(object)  # every number of the finished analysis, just before finished


class ToleranceActions:
    """Runs the tolerance analysis of the window's design and opens its report (see the module
    docstring).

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
        self.report: Path | None = None  # the report of the run under way, or the last run
        self.report_builds: int | None = None  # how many builds its page holds; None: none yet
        # The numbers of the last run that finished (None before any), kept for the agents'
        # get_open_tolerance_report (#295). A run under way, cancelled or failed leaves it as
        # it is: its page stays open in the browser too.
        self.open_report: OpenToleranceReport | None = None
        # The page last reopened, if it holds no numbers (#296): then there is no open report.
        self.unreadable_report: Path | None = None
        self._run_design: dict = {}  # the design the run under way was started on
        self._run_title = ""
        self._run_started = datetime.now()
        self._fraction = 0.0  # how far the run under way is, and what it is doing
        self._doing = ""
        self._light_errors: BuildErrors | None = None  # as last asked for, in this session
        self._light_source = ""
        self._detector_moves = FIXED
        self.signals = _Signals()
        self.signals.progress.connect(self._show_progress)
        self.signals.page_written.connect(self._page_written)
        self.signals.finished.connect(self._finished)
        self.signals.numbers.connect(self._keep_numbers)
        self.folder_for_unsaved = Path(tempfile.mkdtemp(prefix="raycrafter_tolerance_"))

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
        kind = judged_by(model.state)
        if kind == LIGHT:
            self._ask_about_light()
            return
        reason = tolerancing_unavailable_reason(model.state)
        if reason:
            QMessageBox.information(self.window, "Tolerance analysis", reason)
            return
        dialog = ToleranceDialog(self.window, model, is_parallel=kind == PARALLEL)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        settings = dialog.settings()
        ignore = dialog.own_focus.isChecked()
        # Unless the user changes the tick, the choice stays with the design's own rule
        judged_anew = kind != PARALLEL and ignore != ignores_field_curvature(model.state)
        if judged_anew:
            model.set_ignore_field_curvature(ignore)
        if self._differs(settings):
            model.set_tolerances(**settings)
            judged_anew = True
        if judged_anew:
            self.window.request_update()  # recorded as an undo step, and marks it unsaved
        self.start(dialog.with_monte_carlo)

    def _ask_about_light(self) -> None:
        """The same for a design that collects light (``LightToleranceDialog``)."""
        model = self.window.model
        start = starting_errors(model.state)
        source = "guide" if model.state.tissue_phantom is None else "objective"
        if self._light_errors is not None and self._light_source == source:
            start = replace(  # what the design does not keep, as last asked for
                self._light_errors,
                objective_mm=self._light_errors.objective_mm
                if source == "guide"
                else start.objective_mm,
                lens_mm=start.lens_mm,
                lens_along_mm=start.lens_along_mm,
                tilt_arcmin=start.tilt_arcmin,
            )
        dialog = LightToleranceDialog(self.window, start, self._detector_moves, source)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self._light_errors, self._detector_moves = dialog.errors(), dialog.detector_moves()
        self._light_source = source
        settings = dialog.design_settings()
        if any(
            not math.isclose(value, getattr(model.state.tolerances, name), abs_tol=1e-9)
            for name, value in settings.items()
        ):
            model.set_tolerances(**settings)
            self.window.request_update()
        self.start(light={"errors": asdict(self._light_errors), "moves": self._detector_moves})

    def saved_reports(self) -> list[Path]:
        """The design's saved tolerance reports, newest first: those beside the design file
        named after it, or, for a design never saved, those of this session."""
        project_path = self.window.model.project_path
        folder = project_path.parent if project_path is not None else self.folder_for_unsaved
        stem = project_path.stem if project_path is not None else UNSAVED_STEM
        dated = [
            (when, path)
            for path in folder.glob(f"{stem}{REPORT_SUFFIX}*.html")
            if (when := report_time(path)) is not None
        ]
        return [path for _when, path in sorted(dated, reverse=True)]

    def fill_saved_reports_menu(self, menu: QMenu) -> None:
        """Fill the submenu with the design's saved reports, each opening in the web
        browser; grey it out if there are none."""
        menu.clear()
        reports = self.saved_reports()
        for path in reports:
            when = report_time(path)
            assert when is not None  # only reports with a time are listed
            action = menu.addAction(f"{when.day} {when:%b %Y, %H:%M}")
            assert action is not None
            action.setToolTip(str(path))
            action.triggered.connect(lambda _checked=False, path=path: self.reopen(path))
        menu.setToolTipsVisible(True)
        menu.menuAction().setEnabled(bool(reports))

    def reopen(self, path: Path) -> None:
        """Open a saved report in the web browser, and make it the report the agents read
        (``get_open_tolerance_report``, #296)."""
        webbrowser.open(path.as_uri())
        try:
            data = read_data(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError):
            data = None
        when = report_time(path)
        if data is None or when is None:
            self.open_report, self.unreadable_report = None, path
            return
        self.unreadable_report = None
        self.open_report = OpenToleranceReport(
            data.result,
            data.design,
            when.isoformat(timespec="seconds"),
            "saved report",
            str(path),
            data.title,
        )

    def start(self, with_monte_carlo: bool = True, light: dict | None = None) -> None:
        """Run the analysis of the design as it is now, with a progress dialog. ``light``: for one that
        collects light, its limits (``ToleranceProcess.run``)."""
        model = self.window.model
        state_data = state_to_dict(model.state)
        title = model.project_path.stem if model.project_path is not None else ""
        if self.process is None:
            self.process = ToleranceProcess()
        self.cancelled = False
        self._run_started = datetime.now()
        self.report = report_path(model.project_path, self.folder_for_unsaved, self._run_started)
        self.report_builds = None
        self._run_design, self._run_title = state_data, title
        self._fraction, self._doing = 0.0, "Starting"
        self.progress = QProgressDialog("Starting", "Cancel", 0, PROGRESS_STEPS, self.window)
        self.progress.setWindowTitle("Tolerance analysis")
        self.progress.setWindowModality(Qt.WindowModality.NonModal)
        self.progress.setMinimumDuration(0)
        self.progress.canceled.connect(self.cancel)
        self.progress.show()
        process, signals, path = self.process, self.signals, self.report

        def run() -> None:
            try:
                result = process.run(
                    state_data,
                    title,
                    path,
                    lambda fraction, text: signals.progress.emit(fraction, text),
                    signals.page_written.emit,
                    with_monte_carlo,
                    light=light,
                )
            except (ValueError, RuntimeError, OSError) as error:
                signals.finished.emit(False, str(error))
            else:
                signals.numbers.emit(result)
                signals.finished.emit(True, "")

        threading.Thread(target=run, name="tolerance analysis", daemon=True).start()

    def cancel(self) -> None:
        """Stop the analysis under way."""
        self.cancelled = True
        if self.process is not None:
            self.process.close()

    def stop(self) -> None:
        """Stop any analysis, when the window closes."""
        if self.is_running:
            self.cancel()
            self._mark_stopped()

    def _differs(self, settings: dict) -> bool:
        """True if the dialog's settings change the design's tolerance set."""
        state = self.window.model.state
        tolerances = state.tolerances
        return any(
            (
                settings["decentre_mm"] != tolerances.decentre_mm,
                settings["tilt_deg"] != tolerances.tilt_deg,
                settings["gap_mm"] != tolerances.gap_mm,
                settings["source_decentre_mm"] != tolerances.source_decentre_mm,
                settings["source_tilt_deg"] != tolerances.source_tilt_deg,
                settings["source_gap_mm"] != tolerances.source_gap_mm,
                settings["compensator_gaps"] != compensator_gap_indices(state),
                settings["auto_pick_gap"] != tolerances.auto_pick_gap,
                settings["wavelengths_nm"] != tolerances.wavelengths_nm,
                settings["monte_carlo_builds"] != tolerances.monte_carlo_builds,
                settings["seed"] != tolerances.seed,
                settings.get("return_mirror_tilt_deg", tolerances.return_mirror_tilt_deg)
                != tolerances.return_mirror_tilt_deg,
                settings.get("objective_decentre_mm", tolerances.objective_decentre_mm)
                != tolerances.objective_decentre_mm,
                any(
                    settings.get(name, getattr(tolerances, name)) != getattr(tolerances, name)
                    for name in ("mirror_coarse_tilt_deg", "mirror_fine_tilt_deg")
                ),
                settings.get("assemblies_as_one", tolerances.assemblies_as_one)
                != tolerances.assemblies_as_one,
            )
        )

    def report_snapshot(self) -> ReportSnapshot:
        """What the agents may read of the window's tolerance report: its last finished run,
        or a note on the run under way (``get_open_tolerance_report``, #295)."""
        running = f"{100 * self._fraction:.0f} % done: {self._doing}" if self.is_running else None
        unreadable = None if self.unreadable_report is None else str(self.unreadable_report)
        return ReportSnapshot(self.open_report, running, unreadable)

    def _keep_numbers(self, result: dict) -> None:
        """Keep the numbers of the run that has just finished, for ``report_snapshot``."""
        if self.cancelled or self.report is None:
            return
        self.unreadable_report = None
        self.open_report = OpenToleranceReport(
            result,
            self._run_design,
            self._run_started.isoformat(timespec="seconds"),
            "window",
            str(self.report),
            self._run_title,
        )

    def _show_progress(self, fraction: float, text: str) -> None:
        self._fraction, self._doing = fraction, text
        if self.progress is not None:
            self.progress.setLabelText(text)
            self.progress.setValue(round(fraction * PROGRESS_STEPS))

    def _page_written(self, builds: int) -> None:
        """The report has been written: open it the first time (it reloads itself after)."""
        first = self.report_builds is None
        self.report_builds = builds
        if first and self.report is not None and not self.cancelled:
            webbrowser.open(self.report.as_uri())

    def _finished(self, ran_to_end: bool, problem: str) -> None:
        """Say how the run ended (on the window's thread)."""
        if self.progress is not None:
            self.progress.canceled.disconnect(self.cancel)
            self.progress.close()
            self.progress = None
        status = self.window.statusBar()
        if self.cancelled:
            self._mark_stopped()
            status.showMessage("Tolerance analysis cancelled", STATUS_MESSAGE_MS)
            return
        if not ran_to_end:
            QMessageBox.warning(self.window, "Tolerance analysis", problem)
            return
        message = f"Tolerance report saved: {self.report}"
        if self.window.model.project_path is None:
            message += " (save the design to keep its reports beside it)"
        status.showMessage(message, STATUS_MESSAGE_MS)

    def _mark_stopped(self) -> None:
        """A report left part-way by a cancelled run: stop it reloading, and say so."""
        if self.report is None or self.report_builds is None or not self.report.exists():
            return
        page = self.report.read_text(encoding="utf-8")
        try:
            write_page(self.report, stopped_page(page, self.report_builds))
        except OSError:  # it stays as it was: the reader can still see what it holds
            pass
