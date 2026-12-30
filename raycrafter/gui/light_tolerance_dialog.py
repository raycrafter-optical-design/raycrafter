"""The dialog of Analyse > Tolerance analysis for a design that collects light (#611): how far each part
may be off its place, asked for as the searches for such light paths ask it, and how the detector can
be moved. The page is ``report.bench_tolerance``'s."""

from __future__ import annotations

from dataclasses import replace

from PyQt6.QtWidgets import QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel, QWidget

from raycrafter.core.collection_build_errors import KINDS, MOVES, BuildErrors
from raycrafter.core.collection_builds import BUILDS
from raycrafter.core.mount_presets import MOUNT_PRESETS
from raycrafter.gui.bar_controls import drop_down, number_box
from raycrafter.gui.scrolling_dialog import ScrollingDialog, form_between

BOX_WIDTH_PX = 96
CHOICE_WIDTH_PX = 260
OWN_VALUES = "Your own values"
ARCMIN = 60.0


class LightToleranceDialog(ScrollingDialog):
    """Asks for the limits of the simulated builds.

    Parameters
    ----------
    parent : QWidget or None
    errors : BuildErrors
        What the boxes start with.
    moves : str
        How the detector can be moved, one of ``MOVES``.
    source : str
        What the light comes from: "objective" or "guide".
    """

    def __init__(
        self, parent: QWidget | None, errors: BuildErrors, moves: str, source: str
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Tolerance analysis")
        self._start = errors
        self._source = source
        intro = QLabel(
            "How far off each part may be when it is built. "
            f"{BUILDS} builds are simulated, and the report says how much of the light lands on your "
            "detector, and which mount for it is worth having."
        )
        intro.setWordWrap(True)
        self.mount = drop_down(CHOICE_WIDTH_PX)
        for preset in MOUNT_PRESETS.values():
            self.mount.addItem(preset.name, preset.key)
        self.mount.setPlaceholderText(OWN_VALUES)
        self.mount.setToolTip("Fills in the three limits of the lenses")
        self.boxes: dict[str, QDoubleSpinBox] = {}
        layout = QFormLayout()
        layout.addRow("Lenses held in", self.mount)
        for kind in KINDS:
            box = number_box(BOX_WIDTH_PX, (0.0, kind.most), kind.decimals, kind.unit)
            box.setValue(getattr(errors, kind.key))
            box.setToolTip("\u00b1: at most this much off, to both sides")
            self.boxes[kind.key] = box
            layout.addRow(kind.name_for(source), box)
        self.moves = drop_down(CHOICE_WIDTH_PX)
        for key, words in MOVES.items():
            self.moves.addItem(words, key)
        self.moves.setCurrentIndex(self.moves.findData(moves))
        self.moves.setToolTip("How you can move it once all is built, to find the most light")
        layout.addRow("Detector can be moved", self.moves)
        self._show_matching_mount()
        self.mount.currentIndexChanged.connect(self._fill_in_mount)
        for key in ("lens_mm", "lens_along_mm", "tilt_arcmin"):
            self.boxes[key].valueChanged.connect(self._show_matching_mount)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        run = buttons.addButton("Run", QDialogButtonBox.ButtonRole.AcceptRole)
        assert run is not None
        run.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.lay_out(form_between(intro, layout), buttons)

    def errors(self) -> BuildErrors:
        """The limits in the boxes; one left as it was keeps every decimal."""
        shown = {key: box.value() for key, box in self.boxes.items()}
        changed = {
            key: value
            for key, value in shown.items()
            if abs(value - getattr(self._start, key)) > 0.5 * 10.0 ** -self.boxes[key].decimals()
        }
        return replace(self._start, **changed)

    def detector_moves(self) -> str:
        """How the detector can be moved, one of ``MOVES``."""
        return str(self.moves.currentData())

    def design_settings(self) -> dict[str, float]:
        """Those that are the design's own tolerances, for ``OpticalModel.set_tolerances``."""
        errors = self.errors()
        objective = (
            {"objective_decentre_mm": errors.objective_mm} if self._source == "objective" else {}
        )
        return {
            **objective,
            "decentre_mm": errors.lens_mm,
            "gap_mm": errors.lens_along_mm,
            "tilt_deg": errors.tilt_arcmin / ARCMIN,
        }

    def _show_matching_mount(self) -> None:
        values = [self.boxes[key].value() for key in ("lens_mm", "lens_along_mm", "tilt_arcmin")]
        found = -1
        for number, preset in enumerate(MOUNT_PRESETS.values()):
            its_own = (preset.decentre_mm, preset.gap_mm, ARCMIN * preset.tilt_deg)
            if all(abs(one - other) < 0.005 for one, other in zip(values, its_own, strict=True)):
                found = number
        self.mount.blockSignals(True)  # shown, not chosen
        self.mount.setCurrentIndex(found)
        self.mount.blockSignals(False)

    def _fill_in_mount(self) -> None:
        preset = MOUNT_PRESETS[self.mount.currentData()]
        for key, value in (
            ("lens_mm", preset.decentre_mm),
            ("lens_along_mm", preset.gap_mm),
            ("tilt_arcmin", ARCMIN * preset.tilt_deg),
        ):
            self.boxes[key].blockSignals(True)
            self.boxes[key].setValue(value)
            self.boxes[key].blockSignals(False)
