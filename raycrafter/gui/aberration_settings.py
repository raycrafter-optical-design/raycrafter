"""The aberrations panel (#323): a paraxial lens's Seidel aberrations, beside the side view.

The panel sits at the right of the side view until its close button is pressed; it is opened
from the paraxial lens's "Aberrations" button in the context bar or its right-click menu
(``gui.aberration_actions`` decides which lens it shows). It holds a tick box that switches
the lens's five Seidel terms on and off, with the full field and the wavelength beside it, a
slider for each term in waves, a row with "Fill this lens", a "Colour by height" tick box
(#360, a teaching view of the ray fan; greyed unless the design has one field) and the Petzval
part of the field curvature, and one short line saying how much of the lens the design uses. The lens's name is
the panel's tooltip. It is in waves only: the report's Seidel card gives the sums in mm too. The
panel is as short as it can be, as a 13-inch screen leaves little height beside the side view.

Nothing in it is shown or hidden as the settings change: unticking the box only greys the
rows, so no control moves. The physics is ``raycrafter.core.aberrated_lens``; the panel only
shows and sets a ``LensAberrations``.
"""

from __future__ import annotations

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtGui import QResizeEvent
from PyQt6.QtWidgets import (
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
    waves,
)
from raycrafter.core.state import DEFAULT_WAVELENGTH_NM, LensAberrations
from raycrafter.gui.bar_controls import BOX_HEIGHT_PX, GROUP_GAP_PX, SLIM_PROPERTY, number_box
from raycrafter.gui.scaled_slider import CentredSlider
from raycrafter.gui.style import check_box
from raycrafter.gui.tool_icons import close_icon

SLIDER_MAXIMUM_WAVES = 5.0  # each slider's ends; the box takes more
BOX_LIMIT_WAVES = 1000.0
FULL_FIELD_LIMITS_DEG = (0.1, 89.9)
TERM_BOX_WIDTH_PX = 96  # "-1000.00 λ" and the arrows, with room for Linux's wider serif
FULL_FIELD_BOX_WIDTH_PX = 72
BOX_ARROWS_PX = 20  # a number box's arrows, right of its text
SLIDER_ROOM_PX = 150  # the sliders' width as the panel opens (they give way to a scroll bar)
ROW_GAP_PX = 2
COLUMN_GAP_PX = 6
CONTENT_MARGINS_PX = (10, 6, 8, 6)  # left, top, right, bottom
CLOSE_ICON_PX = 14
NO_VALUE = "–"  # the Petzval term while the box is not ticked
TYPICAL_PETZVAL = "-99.99 λ"
RIGHT_ALIGNED = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter

# Tooltips are a few words (CLAUDE.md); the explanation is in the user docs (seidel-lens.html).
ENABLED_TOOLTIP = "Switch the five Seidel terms on or off"
FULL_FIELD_TOOLTIP = "Field angle at which H = 1"
WAVELENGTH_TOOLTIP = "The selected field's wavelength"
TERM_TOOLTIP = "Waves at the rim and full field"
PETZVAL_TOOLTIP = "W220 − W222 / 2"
FILL_TOOLTIP = "Make this lens the stop the beams fill"
COLOUR_BY_HEIGHT_TOOLTIP = "Colour rays, spot and ray fan by height in the pupil"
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
    colour_by_height_toggled(bool)
        The user ticked or unticked "Colour by height".
    close_requested
        The close button was pressed.
    """

    aberrations_changed = pyqtSignal(object)
    drag_finished = pyqtSignal()
    fill_requested = pyqtSignal()
    colour_by_height_toggled = pyqtSignal(bool)
    close_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("aberrationPanel")  # framed in raycrafter.gui.style
        self.wavelength_nm = DEFAULT_WAVELENGTH_NM  # the waves shown are of this wavelength
        self.has_lens = False  # False: nothing to show (see show_no_lens)
        self.fillable = False  # a lens on the bench, not the next one: "Fill this lens" works
        self.editable = True  # False: shown greyed, as an instrument's lens changes only with it
        self.sliders: dict[str, CentredSlider] = {}
        self.term_rows: dict[str, list[QWidget]] = {}

        self.content = QWidget()
        self.content.setObjectName("aberrationContent")
        grid = QGridLayout(self.content)
        grid.setContentsMargins(*CONTENT_MARGINS_PX)
        grid.setHorizontalSpacing(COLUMN_GAP_PX)
        grid.setVerticalSpacing(ROW_GAP_PX)
        grid.setColumnStretch(1, 1)  # the sliders take the spare width
        grid.addLayout(self._build_header(), 0, 0, 1, 2)
        for number, name in enumerate(TERM_NAMES):
            self._build_term_row(grid, 1 + number, name)
        last_row = 1 + len(TERM_NAMES)
        self._build_petzval_row(grid, last_row)
        self.note_label = ElidedLabel()  # the line can be long: a row of its own, full width
        self.note_label.setObjectName("hintLabel")
        grid.addWidget(self.note_label, last_row + 1, 0, 1, 2)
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
        """The tick box, the full field and the wavelength of the waves, and the close button."""
        self.enabled_box = check_box("Seidel aberrations")
        self.enabled_box.setObjectName("aberrationTitle")
        self.enabled_box.setToolTip(ENABLED_TOOLTIP)
        self.full_field_label = QLabel("Full field")
        self.full_field = number_box(FULL_FIELD_BOX_WIDTH_PX, FULL_FIELD_LIMITS_DEG, 1, " °")
        self.full_field.setToolTip(FULL_FIELD_TOOLTIP)
        self.wavelength_label = ElidedLabel()
        self.wavelength_label.setObjectName("hintLabel")
        self.wavelength_label.setToolTip(WAVELENGTH_TOOLTIP)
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
        header.addSpacing(GROUP_GAP_PX - COLUMN_GAP_PX)
        header.addWidget(self.full_field_label)
        header.addWidget(self.full_field)
        header.addWidget(self.wavelength_label, stretch=1)
        header.addWidget(self.close_button)
        return header

    def _build_term_row(self, grid: QGridLayout, row: int, name: str) -> None:
        """One term: its name, slider and box (waves)."""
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
        grid.addWidget(label, row, 0)
        grid.addWidget(slider, row, 1)
        self.sliders[name] = slider
        self.term_rows[name] = [label, slider]

    def _build_petzval_row(self, grid: QGridLayout, row: int) -> None:
        """ "Fill this lens" under the term names; right of it "Colour by height" and the
        Petzval part of the field curvature (read only), its value under the boxes' values.
        (A row of its own for the tick box would make the panel scroll in a 700 px window.)"""
        self.fill_button = QPushButton("Fill this lens")
        self.fill_button.setObjectName("slimButton")
        self.fill_button.setFixedHeight(BOX_HEIGHT_PX)
        self.fill_button.setToolTip(FILL_TOOLTIP)
        self.fill_button.clicked.connect(lambda _checked: self.fill_requested.emit())
        self.petzval_name = QLabel("Petzval")
        self.petzval_label = QLabel()
        self.petzval_label.setAlignment(RIGHT_ALIGNED)
        # Its value lines up with the numbers in the boxes above, left of their arrows, and
        # keeps room for a typical one, so that "Petzval" does not move as the digits change.
        self.petzval_label.setContentsMargins(0, 0, BOX_ARROWS_PX, 0)
        typical_px = self.petzval_label.fontMetrics().horizontalAdvance(TYPICAL_PETZVAL)
        self.petzval_label.setMinimumWidth(typical_px + BOX_ARROWS_PX)
        for widget in (self.petzval_name, self.petzval_label):
            widget.setToolTip(PETZVAL_TOOLTIP)
        self.colour_by_height_box = check_box("Colour by height")
        self.colour_by_height_box.setToolTip(COLOUR_BY_HEIGHT_TOOLTIP)
        self.colour_by_height_box.setEnabled(False)
        self.colour_by_height_box.toggled.connect(self.colour_by_height_toggled.emit)
        right_part = QHBoxLayout()
        right_part.setSpacing(COLUMN_GAP_PX)
        right_part.addWidget(self.colour_by_height_box)
        right_part.addStretch(1)
        right_part.addWidget(self.petzval_name)
        right_part.addWidget(self.petzval_label)
        grid.addWidget(self.fill_button, row, 0)
        grid.addLayout(right_part, row, 1)
        self.petzval_row = right_part

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt's name)
        """Every column at its least width, but the sliders ``SLIDER_ROOM_PX`` wide, so that
        they can give way to a vertical scroll bar in a short window. The sliders' column may
        already be wider than they need, for the row under them ("Colour by height" and the
        Petzval term): only what that leaves them short is added."""
        slider = self.sliders[TERM_NAMES[0]]
        slider_least = slider.slider.minimumSizeHint().width()
        slider_least = max(slider_least, slider.slider.minimumWidth())
        sliders_column = slider.minimumSizeHint().width()  # its slider and box
        under_sliders = self.petzval_row.minimumSize().width()
        wanted = max(sliders_column + max(SLIDER_ROOM_PX - slider_least, 0), under_sliders)
        least = self.content.minimumSizeHint().width()
        border = 2 * self.layout().contentsMargins().left()
        return QSize(least + wanted - max(sliders_column, under_sliders) + border, 0)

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
        editable: bool = True,
    ) -> None:
        """Show a lens's aberrations (None: a plain paraxial lens) in waves of
        ``wavelength_nm``, without emitting ``aberrations_changed``.

        ``title`` names the lens (the panel's tooltip); ``fillable`` is False for the next lens to be placed, which
        has no beams to fit; ``note`` is the line on how much of the lens the design uses. A
        plain lens shows ``switched_off`` greyed (the terms it had before the box was unticked,
        which ticking it gives back), or zeros. With ``editable`` False (a lens of a live
        instrument, #398) every control is greyed.
        """
        self.has_lens = True
        self.fillable = fillable
        self.editable = editable
        self.wavelength_nm = wavelength_nm
        self.setToolTip(title)
        self.wavelength_label.set_full_text(f"{wavelength_nm:g} nm")
        self.note_label.set_full_text(note)
        shown = aberrations or switched_off or LensAberrations()
        self._show_values(aberrations is not None, shown)

    def show_no_lens(self) -> None:
        """Show that there is no lens to set: everything greyed, the values cleared."""
        self.has_lens = False
        self.fillable = False
        self.editable = True
        self.setToolTip(NO_LENS_TEXT)
        self.wavelength_label.set_full_text("")
        self.note_label.set_full_text(NO_LENS_TEXT)
        self._show_values(False, LensAberrations())

    def show_note(self, note: str) -> None:
        """Show the line on how much of the lens the design uses ("" for none)."""
        self.note_label.set_full_text(note)

    def show_colour_by_height(self, available: bool, reason: str = "") -> None:
        """Enable "Colour by height", or grey it out (and untick it, quietly) with the
        reason as its tooltip."""
        box = self.colour_by_height_box
        box.setEnabled(available)
        box.setToolTip(COLOUR_BY_HEIGHT_TOOLTIP if available else reason)
        if not available and box.isChecked():
            box.blockSignals(True)
            box.setChecked(False)
            box.blockSignals(False)

    def colour_by_height(self) -> bool:
        """True while "Colour by height" is ticked."""
        return self.colour_by_height_box.isChecked()

    def is_dragging(self) -> bool:
        """True while the mouse holds one of the sliders."""
        return any(slider.is_dragging() for slider in self.sliders.values())

    def end_drag(self) -> None:
        """Let go of the slider held, as a release of the mouse does."""
        for slider in self.sliders.values():
            slider.end_drag()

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
        """Grey the rows while the box is not ticked; show the Petzval term."""
        on = aberrations is not None
        self.enabled_box.setEnabled(self.has_lens and self.editable)
        rows = [widget for row in self.term_rows.values() for widget in row]
        for widget in (self.full_field_label, self.full_field, *rows):
            widget.setEnabled(on and self.editable)
        for widget in (self.petzval_name, self.petzval_label):
            widget.setEnabled(on)
        self.fill_button.setEnabled(on and self.fillable and self.editable)
        if aberrations is None:
            self.petzval_label.setText(NO_VALUE)
            return
        petzval = waves(petzval_um(aberrations), self.wavelength_nm)
        self.petzval_label.setText(f"{petzval:.2f} λ")


class ElidedLabel(QLabel):
    """A one-line label that shortens its text with "…" when it has too little room, so a long
    name or note never widens the panel or runs past its edge. Shortened, its tooltip is its
    whole text."""

    def __init__(self) -> None:
        super().__init__()
        self.full_text = ""
        self.label_tooltip = ""  # the tooltip while the text is whole
        self.setMinimumWidth(1)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def set_full_text(self, text: str) -> None:
        """Show ``text``, shortened to fit."""
        self.full_text = text
        self._show_elided()

    def setToolTip(self, text: str) -> None:  # noqa: N802 (Qt's name)
        self.label_tooltip = text
        self._show_elided()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 (Qt's name)
        super().resizeEvent(event)
        self._show_elided()

    def _show_elided(self) -> None:
        metrics = self.fontMetrics()
        shown = metrics.elidedText(self.full_text, Qt.TextElideMode.ElideRight, self.width())
        if shown != self.text():
            self.setText(shown)
        super().setToolTip(self.label_tooltip if shown == self.full_text else self.full_text)
