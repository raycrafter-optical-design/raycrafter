"""The window of numbers for the glass, opened from the status bar: what the lenses transmit
(#88), the light's polarisation behind each part that changes it (#592), the dispersion the lenses
add and how long a short pulse becomes (#87)."""

from __future__ import annotations

from collections.abc import Sequence

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from raycrafter.core.dispersion import DispersionResult
from raycrafter.core.plot_geometry import gdd_text, percent_text
from raycrafter.core.polarisation import SHARE_NAME, PolarisationResult, share_words
from raycrafter.core.transmission import TransmissionResult
from raycrafter.gui.polarisation_table import PolarisationTable
from raycrafter.gui.style import section_label
from raycrafter.report.glass_report import coating_text

DEFAULT_PULSE_FS = 100.0
SIZE_PX = (720, 420)
SIZE_WITH_POLARISATION_PX = (1080, 760)  # wider if the table needs it
ROOM_PX = 40  # on the table's two sides
NOT_COUNTED = "not counted"  # the transmission of a microscope objective (#527)
HEADINGS = ("Lens", "Transmission", "GDD (fs²)", "Coating")
COATING_COLUMN = 3  # words, and only for a lens whose transmission is given


class GlassDialog(QDialog):
    """Non-modal: it stays open and follows the design.

    Attributes
    ----------
    pulse_box : QDoubleSpinBox
        The input pulse duration (fs). It is not part of the design.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Transmission and pulse dispersion")
        self.resize(*SIZE_PX)
        self._dispersion: DispersionResult | None = None
        self._sized_for_polarisation = False

        self.heading = QLabel()
        self.heading.setWordWrap(True)
        self.table = QTableWidget(0, len(HEADINGS))
        self.table.setHorizontalHeaderLabels(HEADINGS)
        header = self.table.horizontalHeader()
        for column in range(len(HEADINGS)):  # the words share what the numbers leave
            in_words = column in (0, COATING_COLUMN)
            modes = QHeaderView.ResizeMode
            header.setSectionResizeMode(
                column, modes.Stretch if in_words else modes.ResizeToContents
            )
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)

        # Only for a design in polarised light, or with a part that shares it out (#592)
        self.polarisation_title = section_label("Polarisation along the central ray")
        self.polarisation_table = PolarisationTable()

        self.pulse_box = QDoubleSpinBox()
        self.pulse_box.setRange(1.0, 100000.0)
        self.pulse_box.setDecimals(0)
        self.pulse_box.setValue(DEFAULT_PULSE_FS)
        self.pulse_box.setSuffix(" fs")
        self.pulse_box.setToolTip("Full width at half maximum of an unchirped Gaussian pulse")
        self.pulse_box.valueChanged.connect(self._show_output_pulse)
        self.output_label = QLabel()
        form = QFormLayout()
        form.addRow("Pulse going in", self.pulse_box)
        form.addRow("Pulse coming out", self.output_label)

        self.notes = QLabel()
        self.notes.setWordWrap(True)
        self.notes.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        layout = QVBoxLayout(self)
        layout.addWidget(self.heading)
        layout.addWidget(self.table, stretch=1)
        layout.addWidget(self.polarisation_title)
        layout.addWidget(self.polarisation_table, stretch=2)
        layout.addLayout(form)
        layout.addWidget(self.notes)

    def show_results(
        self,
        transmission: TransmissionResult,
        dispersion: DispersionResult,
        polarisation: Sequence[PolarisationResult] = (),
    ) -> None:
        """Show the numbers of the design as it is now. ``polarisation`` has a result per
        wavelength, or none for a design with nothing polarised."""
        for widget in (self.polarisation_title, self.polarisation_table):
            widget.setVisible(bool(polarisation))
        self.polarisation_table.show_results(polarisation)
        if polarisation and not self._sized_for_polarisation:  # once: the user may resize it
            self._sized_for_polarisation = True
            size = QSize(*SIZE_WITH_POLARISATION_PX)
            wanted_px = self.polarisation_table.whole_width_px() + ROOM_PX
            screen_px = self.screen().availableSize().width()
            size.setWidth(max(size.width(), min(wanted_px, screen_px)))
            self.resize(self.size().expandedTo(size))
        self._dispersion = dispersion
        heading = (
            f"Field {transmission.field_index} ({transmission.wavelength_nm:g} nm), along its "
            "central ray. The web report lists every surface."
        )
        gdd_by_lens = {lens.element_index: lens.gdd_fs2 for lens in dispersion.lenses}
        gdd_by_gap = {medium.element_index: medium.gdd_fs2 for medium in dispersion.media}
        if transmission.unavailable_reason and not dispersion.unavailable_reason:
            # A black box (#289): the GDD of each lens and medium, and why there is no transmission.
            heading = f"{heading}\n{transmission.unavailable_reason}"
            rows: list[tuple[str, ...]] = [
                (lens.lens_name, "-", f"{lens.gdd_fs2:,.0f}") for lens in dispersion.lenses
            ]
            rows += [
                (medium.lens_name, "-", f"{medium.gdd_fs2:,.0f}") for medium in dispersion.media
            ]
            total_transmission = "-"
        else:
            if not transmission.lenses and not transmission.black_boxes:
                heading = "No lens of real glass on the bench"
            if transmission.unavailable_reason:
                heading = transmission.unavailable_reason
            surfaces = transmission.surfaces
            rows = [
                (
                    lens.lens_name,
                    percent_text(lens.total),
                    f"{gdd_by_lens.get(lens.element_index, 0):,.0f}",
                    coating_text(
                        [each for each in surfaces if each.element_index == lens.element_index]
                    ),
                )
                for lens in transmission.lenses
            ]
            # A black box (#289): its measured transmission, the source in the notes below.
            rows += [
                (
                    box.lens_name,
                    percent_text(box.transmission),
                    f"{gdd_by_lens.get(box.element_index, 0):,.0f}",
                )
                for box in transmission.black_boxes
            ]
            # Each filled gap (#188): what its medium absorbs, and the GDD it adds.
            rows += [
                (
                    medium.lens_name,
                    percent_text(medium.internal_transmission),
                    f"{gdd_by_gap.get(medium.element_index, 0):,.0f}",
                )
                for medium in transmission.media
            ]
            rows += _rows_not_counted(transmission, dispersion)
            total_transmission = percent_text(transmission.total)
        # A datasheet objective: neither its transmission nor its GDD is known.
        unknown = transmission.objectives_not_counted + dispersion.objectives_not_counted
        rows += [
            (
                name,
                "-" if total_transmission == "-" else NOT_COUNTED,
                "-" if dispersion.unavailable_reason else NOT_COUNTED,
            )
            for name in dict.fromkeys(unknown)
        ]
        self.heading.setText(heading)
        if transmission.polarisation is not None:
            left = share_words(
                transmission.polarisation.share, transmission.polarisation.share_range
            )
            rows.append((SHARE_NAME, left, ""))
        if rows:
            has_media = bool(dispersion.media or transmission.media)
            total_name = "All lenses and media" if has_media else "All lenses"
            if transmission.polarisation is not None:
                total_name = "All of these"
            rows.append((total_name, total_transmission, f"{dispersion.gdd_fs2:,.0f}"))
        self.table.setRowCount(len(rows))
        for row, values in enumerate(rows):
            for column in range(len(HEADINGS)):
                item = QTableWidgetItem(values[column] if column < len(values) else "")
                if column not in (0, COATING_COLUMN):
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                self.table.setItem(row, column, item)
        warned = [each for result in polarisation for each in result.warnings]
        followed = [each for result in polarisation for each in result.notes]
        notes = dict.fromkeys(warned + transmission.notes + followed + dispersion.notes)
        self.notes.setText("\n".join(f"• {note}" for note in notes))
        self._show_output_pulse()

    def _show_output_pulse(self) -> None:
        result = self._dispersion
        if result is None or result.unavailable_reason:
            self.output_label.setText("-")
            return
        duration_fs = result.pulse_duration_fs(self.pulse_box.value())
        said = f"GDD {gdd_text(result.gdd_fs2)}"
        if result.objectives_not_counted:
            said += "; the objective comes on top"
        self.output_label.setText(f"{duration_fs:,.0f} fs   ({said})")


def _rows_not_counted(
    transmission: TransmissionResult, dispersion: DispersionResult
) -> list[tuple[str, str, str]]:
    """The rows of a microscope objective's lenses, and the media between them: left out of the
    transmission (#527), but not of the GDD."""
    if transmission.unavailable_reason:
        return []
    lenses = {lens.element_index for lens in transmission.lenses}
    lenses |= {box.element_index for box in transmission.black_boxes}
    gaps = {each.element_index for each in transmission.media}
    return [
        (lens.lens_name, NOT_COUNTED, f"{lens.gdd_fs2:,.0f}")
        for lens in dispersion.lenses
        if lens.element_index not in lenses
    ] + [
        (medium.lens_name, NOT_COUNTED, f"{medium.gdd_fs2:,.0f}")
        for medium in dispersion.media
        if medium.element_index not in gaps
    ]
