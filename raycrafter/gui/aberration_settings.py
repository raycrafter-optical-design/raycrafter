"""The aberrations panel (#323): a paraxial lens's Seidel aberrations, beside the side view.

The panel sits at the right of the side view until its close button is pressed; it is opened
from the paraxial lens's "Aberrations" button in the context bar or its right-click menu
(``gui.aberration_actions`` decides which lens it shows). It holds a tick box that switches
the lens's five Seidel terms on and off, its full field, a slider for each term in waves at
the selected field's wavelength, the Petzval part of the field curvature, the lens's own
Seidel sums S I to S V in mm (as Zemax gives them), "Fill this lens" and one short line saying
how much of the lens the design uses.

Nothing in it is shown or hidden as the settings change: unticking the box only greys the
rows, so no control moves. The physics is ``raycrafter.core.aberrated_lens``; the panel only
shows and sets a ``LensAberrations``.
"""

from __future__ import annotations

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtGui import QResizeEvent, QShowEvent
from PyQt6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from raycrafter.core.aberrated_lens import (
    TERM_NAMES,
    TERM_TITLES,
    from_waves,
    petzval_um,
    seidel_sums_mm,
    waves,
)
from raycrafter.core.state import DEFAULT_WAVELENGTH_NM, LensAberrations
from raycrafter.gui.bar_controls import BOX_HEIGHT_PX, GROUP_GAP_PX, SLIM_PROPERTY, number_box
from raycrafter.gui.scaled_slider import CentredSlider
from raycrafter.gui.tool_icons import close_icon

SLIDER_MAXIMUM_WAVES = 5.0  # each slider's ends; the box takes more
BOX_LIMIT_WAVES = 1000.0
FULL_FIELD_LIMITS_DEG = (0.1, 89.9)
TERM_BOX_WIDTH_PX = 84  # room for "-999.99 λ" and the arrows
FULL_FIELD_BOX_WIDTH_PX = 72
BOX_ARROWS_PX = 20  # a number box's arrows, right of its text
SLIDER_ROOM_PX = 100  # the sliders' width as the panel opens (they give way to a scroll bar)
ROW_GAP_PX = 2
COLUMN_GAP_PX = 6
SUMS_GAP_PX = 14  # between the terms' boxes and the sums
CONTENT_MARGINS_PX = (10, 6, 8, 6)  # left, top, right, bottom
CLOSE_ICON_PX = 14
NUMERALS = ("I", "II", "III", "IV", "V")
NO_VALUE = "–"  # a sum or the Petzval term while the box is not ticked
WIDEST_SUM_TEXT = "-8.88e-03"  # the sums' column is this wide whatever they are
NUMERAL_GAP_PX = 6  # extra room between "S IV" and its value
RIGHT_ALIGNED = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter

# Tooltips are a few words (CLAUDE.md); the explanation is in the user docs (seidel-lens.html).
ENABLED_TOOLTIP = "Switch the five Seidel terms on or off"
FULL_FIELD_TOOLTIP = "Field angle at which H = 1"
WAVELENGTH_TOOLTIP = "The selected field's wavelength"
TERM_TOOLTIP = "Waves at the rim and full field"
PETZVAL_TOOLTIP = "W220 − W222 / 2"
SUMS_TOOLTIP = "This lens's own sums, as in Zemax"
FILL_TOOLTIP = "Make this lens the stop the beams fill"
CLOSE_TOOLTIP = "Close"
NO_LENS_TEXT = "Select a paraxial lens"


class AberrationPanel(QFrame):
    """The Seidel aberrations of one paraxial lens (or of the next one to be placed).

    Signals
    -------
    aberrations_changed(object)
        The user changed a setting: the new ``LensAberrations``, or None for a plain paraxial
        lens (the box unticked).
    drag_finished
        A slider's handle was released.
    fill_requested
        "Fill this lens" was pressed.
    close_requested
        The close button was pressed.
    """

    aberrations_changed = pyqtSignal(object)
    drag_finished = pyqtSignal()
    fill_requested = pyqtSignal()
    close_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("aberrationPanel")  # framed in raycrafter.gui.style
        self.wavelength_nm = DEFAULT_WAVELENGTH_NM  # the waves shown are of this wavelength
        self.has_lens = False  # False: nothing to show (see show_no_lens)
        self.fillable = False  # a lens on the bench, not the next one: "Fill this lens" works
        self.sliders: dict[str, CentredSlider] = {}
        self.sum_labels: list[QLabel] = []
        self.term_rows: dict[str, list[QWidget]] = {}

        self.content = QWidget()
        self.content.setObjectName("aberrationContent")
        grid = QGridLayout(self.content)
        grid.setContentsMargins(*CONTENT_MARGINS_PX)
        grid.setHorizontalSpacing(COLUMN_GAP_PX)
        grid.setVerticalSpacing(ROW_GAP_PX)
        grid.setColumnStretch(1, 1)  # the sliders take the spare width
        grid.setColumnMinimumWidth(2, SUMS_GAP_PX - 2 * COLUMN_GAP_PX)
        grid.addLayout(self._build_header(), 0, 0, 1, 5)
        self._build_field_row(grid, 1)
        for number, name in enumerate(TERM_NAMES):
            self._build_term_row(grid, 2 + number, name, number)
        last_row = 2 + len(TERM_NAMES)
        self._build_petzval_row(grid, last_row)
        grid.addLayout(self._build_footer(), last_row + 1, 0, 1, 5)
        for row in range(last_row + 2):
            grid.setRowMinimumHeight(row, BOX_HEIGHT_PX)
        grid.setRowStretch(last_row + 2, 1)  # spare height goes below the rows

        # Scrolls only if the window is too short for it; its width never changes.
        self.scroll_area = QScrollArea()
        self.scroll_area.setObjectName("aberrationScroll")
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_area.setWidget(self.content)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(1, 1, 1, 1)  # inside the frame's border
        layout.addWidget(self.scroll_area)
        # As wide as its contents ask (``sizeHint``), whatever the font; its height is the row's.
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Ignored)

        self.enabled_box.toggled.connect(lambda _checked: self._emit_change())
        self.full_field.valueChanged.connect(lambda _value: self._emit_change())
        self.show_no_lens()

    # ------------------------------------------------------------------ building

    def _build_header(self) -> QHBoxLayout:
        """The tick box, the lens's name and the close button."""
        self.enabled_box = QCheckBox("Seidel aberrations")
        self.enabled_box.setObjectName("aberrationTitle")
        self.enabled_box.setToolTip(ENABLED_TOOLTIP)
        self.lens_label = ElidedLabel()
        self.lens_label.setObjectName("hintLabel")
        self.close_button = QToolButton()
        self.close_button.setObjectName("closeButton")
        self.close_button.setIcon(close_icon(CLOSE_ICON_PX))
        self.close_button.setIconSize(QSize(CLOSE_ICON_PX, CLOSE_ICON_PX))
        self.close_button.setAutoRaise(True)
        self.close_button.setToolTip(CLOSE_TOOLTIP)
        self.close_button.clicked.connect(lambda _checked: self.close_requested.emit())
        header = QHBoxLayout()
        header.setSpacing(COLUMN_GAP_PX)
        header.addWidget(self.enabled_box)
        header.addWidget(self.lens_label, stretch=1)
        header.addWidget(self.close_button)
        return header

    def _build_field_row(self, grid: QGridLayout, row: int) -> None:
        """The full field, the wavelength of the waves, and the heading of the sums."""
        self.full_field_label = QLabel("Full field")
        self.full_field = number_box(FULL_FIELD_BOX_WIDTH_PX, FULL_FIELD_LIMITS_DEG, 1, " °")
        self.full_field.setToolTip(FULL_FIELD_TOOLTIP)
        self.wavelength_label = ElidedLabel()
        self.wavelength_label.setObjectName("hintLabel")
        self.wavelength_label.setToolTip(WAVELENGTH_TOOLTIP)
        field_row = QHBoxLayout()
        field_row.setSpacing(COLUMN_GAP_PX)
        field_row.addWidget(self.full_field)
        field_row.addSpacing(GROUP_GAP_PX - COLUMN_GAP_PX)
        field_row.addWidget(self.wavelength_label, stretch=1)
        grid.addWidget(self.full_field_label, row, 0)
        grid.addLayout(field_row, row, 1)
        self.sums_heading = QLabel("Sums (mm)")
        self.sums_heading.setObjectName("hintLabel")
        self.sums_heading.setAlignment(RIGHT_ALIGNED)
        self.sums_heading.setToolTip(SUMS_TOOLTIP)
        grid.addWidget(self.sums_heading, row, 3, 1, 2)

    def _build_term_row(self, grid: QGridLayout, row: int, name: str, number: int) -> None:
        """One term: its name, slider and box (waves), and the matching Seidel sum (mm)."""
        label = QLabel(f"{name} {TERM_TITLES[name]}")
        slider = CentredSlider(
            SLIDER_MAXIMUM_WAVES,
            (-BOX_LIMIT_WAVES, BOX_LIMIT_WAVES),
            suffix=" λ",
            decimals=2,
            slider_width_px=None,
            box_width_px=TERM_BOX_WIDTH_PX,
        )
        slider.box.setFixedHeight(BOX_HEIGHT_PX)
        slider.box.setAlignment(RIGHT_ALIGNED)
        slider.box.setProperty(SLIM_PROPERTY, True)  # the context bar's slim boxes
        slider.setToolTip(TERM_TOOLTIP)
        slider.value_changed.connect(lambda _value: self._emit_change())
        slider.drag_finished.connect(self.drag_finished.emit)
        numeral = QLabel(f"S {NUMERALS[number]}")
        value = QLabel()
        value.setAlignment(RIGHT_ALIGNED)
        for widget in (numeral, value):
            widget.setToolTip(SUMS_TOOLTIP)
        grid.addWidget(label, row, 0)
        grid.addWidget(slider, row, 1)
        grid.addWidget(numeral, row, 3)
        grid.addWidget(value, row, 4)
        self.sliders[name] = slider
        self.sum_labels.append(value)
        self.term_rows[name] = [label, slider, numeral, value]

    def _build_petzval_row(self, grid: QGridLayout, row: int) -> None:
        """The Petzval part of the field curvature, read only, under the boxes' values."""
        self.petzval_name = QLabel("Petzval")
        self.petzval_label = QLabel()
        self.petzval_label.setAlignment(RIGHT_ALIGNED)
        # Its value lines up with the numbers in the boxes above, left of their arrows.
        self.petzval_label.setContentsMargins(0, 0, BOX_ARROWS_PX, 0)
        for widget in (self.petzval_name, self.petzval_label):
            widget.setToolTip(PETZVAL_TOOLTIP)
        grid.addWidget(self.petzval_name, row, 0)
        grid.addWidget(self.petzval_label, row, 1)

    def _build_footer(self) -> QHBoxLayout:
        """ "Fill this lens" and the line saying how much of the lens the design uses."""
        self.fill_button = QPushButton("Fill this lens")
        self.fill_button.setObjectName("slimButton")
        self.fill_button.setFixedHeight(BOX_HEIGHT_PX)
        self.fill_button.setToolTip(FILL_TOOLTIP)
        self.fill_button.clicked.connect(lambda _checked: self.fill_requested.emit())
        self.note_label = ElidedLabel()
        self.note_label.setObjectName("hintLabel")
        footer = QHBoxLayout()
        footer.setSpacing(COLUMN_GAP_PX + 2)
        footer.addWidget(self.fill_button)
        footer.addWidget(self.note_label, stretch=1)
        return footer

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 (Qt's name)
        """Size the sums' column in the font the panel is shown in (the window's style sheet
        reaches the panel only once it is in the window)."""
        super().showEvent(event)
        for label in self.sum_labels:
            widest_px = label.fontMetrics().horizontalAdvance(WIDEST_SUM_TEXT)
            label.setMinimumWidth(widest_px + NUMERAL_GAP_PX)
        self.updateGeometry()

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt's name)
        """Every column at its least width, but the sliders ``SLIDER_ROOM_PX`` wide, so that
        they can give way to a vertical scroll bar in a short window."""
        slider = self.sliders[TERM_NAMES[0]]
        slider_least = slider.slider.minimumSizeHint().width()
        slider_least = max(slider_least, slider.slider.minimumWidth())
        least = self.content.minimumSizeHint().width()
        border = 2 * self.layout().contentsMargins().left()
        return QSize(least + max(SLIDER_ROOM_PX - slider_least, 0) + border, 0)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 (Qt's name)
        return self.sizeHint()

    # ------------------------------------------------------------------ showing

    def aberrations(self) -> LensAberrations | None:
        """What the panel shows: None while the box is not ticked."""
        return self.terms_shown() if self.enabled_box.isChecked() else None

    def terms_shown(self) -> LensAberrations:
        """The full field and terms the panel shows, ticked or not."""
        coefficients = {name: slider.value() for name, slider in self.sliders.items()}
        return from_waves(coefficients, self.full_field.value(), self.wavelength_nm)

    def show_lens(
        self,
        title: str,
        aberrations: LensAberrations | None,
        wavelength_nm: float,
        fillable: bool,
        note: str = "",
        switched_off: LensAberrations | None = None,
    ) -> None:
        """Show a lens's aberrations (None: a plain paraxial lens) in waves of
        ``wavelength_nm``, without emitting ``aberrations_changed``.

        ``title`` names the lens; ``fillable`` is False for the next lens to be placed, which
        has no beams to fit; ``note`` is the line on how much of the lens the design uses. A
        plain lens shows ``switched_off`` greyed (the terms it had before the box was unticked,
        which ticking it gives back), or zeros.
        """
        self.has_lens = True
        self.fillable = fillable
        self.wavelength_nm = wavelength_nm
        self.lens_label.set_full_text(title)
        self.wavelength_label.set_full_text(f"λ = {wavelength_nm:g} nm")
        self.note_label.set_full_text(note)
        shown = aberrations or switched_off or LensAberrations()
        self._show_values(aberrations is not None, shown)

    def show_no_lens(self) -> None:
        """Show that there is no lens to set: everything greyed, the values cleared."""
        self.has_lens = False
        self.fillable = False
        self.lens_label.set_full_text(NO_LENS_TEXT)
        self.wavelength_label.set_full_text("")
        self.note_label.set_full_text("")
        self._show_values(False, LensAberrations())

    def show_note(self, note: str) -> None:
        """Show the line on how much of the lens the design uses ("" for none)."""
        self.note_label.set_full_text(note)

    def is_dragging(self) -> bool:
        """True while the mouse holds one of the sliders."""
        return any(slider.is_dragging() for slider in self.sliders.values())

    def _show_values(self, enabled: bool, aberrations: LensAberrations) -> None:
        """Set the box, full field and sliders without emitting a change, then the rest."""
        for widget in (self.enabled_box, self.full_field):
            widget.blockSignals(True)
        self.enabled_box.setChecked(enabled)
        self.full_field.setValue(aberrations.full_field_deg)
        for widget in (self.enabled_box, self.full_field):
            widget.blockSignals(False)
        for name, length in zip(TERM_NAMES, aberrations.coefficients_um()):
            self.sliders[name].set_value(waves(length, self.wavelength_nm))
        self._show_derived(aberrations if enabled else None)

    def _emit_change(self) -> None:
        aberrations = self.aberrations()
        self._show_derived(aberrations)
        if aberrations is None:
            self.note_label.set_full_text("")
        self.aberrations_changed.emit(aberrations)

    def _show_derived(self, aberrations: LensAberrations | None) -> None:
        """Grey the rows while the box is not ticked; show the Petzval term and the sums."""
        on = aberrations is not None
        self.enabled_box.setEnabled(self.has_lens)
        rows = [widget for row in self.term_rows.values() for widget in row]
        for widget in (self.full_field_label, self.full_field, *rows):
            widget.setEnabled(on)
        for widget in (self.petzval_name, self.petzval_label, self.sums_heading):
            widget.setEnabled(on)
        self.fill_button.setEnabled(on and self.fillable)
        if aberrations is None:
            self.petzval_label.setText(NO_VALUE)
            for label in self.sum_labels:
                label.setText(NO_VALUE)
            return
        petzval = waves(petzval_um(aberrations), self.wavelength_nm)
        self.petzval_label.setText(f"{petzval:.2f} λ")
        for label, value in zip(self.sum_labels, seidel_sums_mm(aberrations)):
            label.setText("0" if value == 0.0 else f"{value:.2e}")


class ElidedLabel(QLabel):
    """A one-line label that shortens its text with "…" when it has too little room, so a long
    name or note never widens the panel or runs past its edge."""

    def __init__(self) -> None:
        super().__init__()
        self.full_text = ""
        self.setMinimumWidth(1)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def set_full_text(self, text: str) -> None:
        """Show ``text``, shortened to fit."""
        self.full_text = text
        self._show_elided()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 (Qt's name)
        super().resizeEvent(event)
        self._show_elided()

    def _show_elided(self) -> None:
        metrics = self.fontMetrics()
        shown = metrics.elidedText(self.full_text, Qt.TextElideMode.ElideRight, self.width())
        if shown != self.text():
            self.setText(shown)
