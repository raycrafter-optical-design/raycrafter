"""The tissue phantom's controls, which the field editor shows in place of the fields' values
while its "Light" drop-down is on "Tissue phantom" (2p_tissue_phantom #71).

A tissue phantom under the design is the source of the light the tissue-phantom analyses
follow (``raycrafter.core.phantom_settings``): another kind of light, beside beams and object
points. The field editor puts the phantom under the design (``switch_on``) or takes it away
(``switch_off``) as the drop-down changes. Here are a preset and the phantom's values (the
scattering length, anisotropy, index, absorption length and wavelength) and the emitter's
(shape, size, thickness and depth). A length of 0 is shown as "none": no scattering, or no
absorption. Beside them a sketch (``raycrafter.gui.phantom_sketch``) shows the tissue under the
coverslip, if there is one, and the objective, with the values, as they change; under it the
phantom's light through the design (``phantom_results``). Under them are the warnings
``phantom_warnings`` gives for the design.

Every edit goes through the model's calls that the agent tools use (``set_tissue_phantom``,
``clear_tissue_phantom``, ``set_emitter``), so undo, unsaved changes and named designs treat
it as any other edit; the window records the step on ``changed``. A refused value is
reported by ``refused`` and the boxes show the design's values again.
"""

from __future__ import annotations

import math
from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QResizeEvent, QShowEvent
from PyQt6.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.core.emitter_points import unscattered_rays_text
from raycrafter.core.field_colours import wavelength_colours
from raycrafter.core.model import OpticalModel
from raycrafter.core.phantom_layout import phantom_layout
from raycrafter.core.phantom_settings import (
    PRESETS,
    emitter_in_use,
    phantom_warnings,
    preset_of,
)
from raycrafter.core.tissue_scattering import Emitter, TissuePhantom
from raycrafter.gui.bar_controls import drop_down, number_box
from raycrafter.gui.phantom_results import PhantomResultsTable
from raycrafter.gui.phantom_sketch import PhantomSketch
from raycrafter.gui.undo_keys import leave_undo_keys_to_window

DEFAULT_PRESET = "ZINTER_2011_LS100"  # what choosing "Tissue phantom" puts under the design
CUSTOM = ""  # the preset drop-down's data for a phantom that is no preset
BOX_WIDTH_PX = 92  # holds "5000.0 µm"
HALF_BOX_WIDTH_PX = 80  # each of the box emitter's two sides, side by side (holds "1000.0")
PRESET_BOX_WIDTH_PX = 150
SHAPES = [("Disc", "disc"), ("Box", "box")]
PENCIL = ("Pencil (test)", "pencil")  # offered only while a script has set one
NONE_TEXT = "none"  # a length of 0 in its box: infinite
SHOWN_DECIMALS = 2  # a box shows no more than this (Rob 261214), unless its own are more,
MAX_SHOWN_DECIMALS = 6  # or a value would then read as 0
PRESET_TIP = "Published phantom values"
MAX_WARNING_LINES = 6  # taller than this, the warnings scroll

# The phantom's values: (attribute, label, (least, most), decimals, unit, tooltip). A length's
# least value, 0, means none (infinite).
PHANTOM_VALUES = [
    (
        "scattering_length_um",
        "Scattering",
        (0.0, 100000.0),
        2,
        " µm",
        "Scattering length l_s",
    ),
    (
        "anisotropy_g",
        "Anisotropy",
        (-0.9999, 0.9999),
        4,
        "",
        "Henyey-Greenstein g",
    ),
    ("refractive_index", "Index", (1.0, 3.0), 4, "", "Refractive index n"),
    (
        "absorption_length_um",
        "Absorption",
        (0.0, 1.0e7),
        1,
        " µm",
        "Absorption length l_a",
    ),
    (
        "wavelength_nm",
        "Wavelength",
        (100.0, 20000.0),
        0,
        " nm",
        "Trace wavelength",
    ),
]
INFINITE_WHEN_ZERO = ("scattering_length_um", "absorption_length_um")
# The emitter's values with a box of their own: (attribute, label, (least, most), tooltip).
EMITTER_VALUES = [
    (
        "thickness_um",
        "Thickness",
        (0.0, 10000.0),
        "How thick the emitting layer is, below its top face",
    ),
    (
        "depth_um",
        "Depth",
        (0.0, 10000.0),
        "Depth of the emitter's top face below the tissue's top (0: at the top)",
    ),
]


class WrappedLines(QScrollArea):
    """Paragraphs of text, each in full and word-wrapped to the width, so that none is cut. The
    height is the text's up to ``MAX_WARNING_LINES`` lines, then the area scrolls, so a long text
    never pushes the controls off the panel. Hidden while there are none; ``label`` holds the text."""

    def __init__(self) -> None:
        super().__init__()
        self.label = QLabel()
        self.label.setWordWrap(True)
        self.label.setTextFormat(Qt.TextFormat.PlainText)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.setWidget(self.label)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.viewport().setAutoFillBackground(False)  # the panel's own background shows
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMinimumWidth(1)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.hide()

    def show_lines(self, lines: list[str]) -> None:
        """Show these paragraphs (none: hide)."""
        self.label.setText("\n".join(f"• {line}" for line in lines))
        self._fit()
        self.setVisible(bool(lines))

    def resizeEvent(self, event: QResizeEvent | None) -> None:  # noqa: N802 (Qt's name)
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        width = max(self.viewport().width(), 1)
        cap = MAX_WARNING_LINES * self.label.fontMetrics().lineSpacing() + 2
        wanted = self.label.heightForWidth(width) + 2
        height = min(wanted, cap)
        if height != self.height():
            self.setFixedHeight(height)


def show_value(box: QDoubleSpinBox, value: float) -> None:
    """Show the model's value: Qt would clamp one outside the box's range, so the range widens
    to hold it (a script may set any value the core accepts). More decimals than usual are
    shown if it has them, up to ``SHOWN_DECIMALS``, and as many as it takes for a small value
    not to read as 0 ("none")."""
    low, high = box.property("usual_limits")
    box.setRange(min(low, value), max(high, value))
    decimals = box.property("usual_decimals")
    while decimals < SHOWN_DECIMALS and round(value, decimals) != value:
        decimals += 1
    while decimals < MAX_SHOWN_DECIMALS and value and not round(value, decimals):
        decimals += 1
    box.setDecimals(decimals)
    box.setValue(value)


def _value_box(
    width_px: int, limits: tuple[float, float], decimals: int, unit: str = ""
) -> QDoubleSpinBox:
    """A slim number box (``bar_controls.number_box``) that leaves undo to the window; its
    usual limits and decimals are kept for ``show_value``."""
    box = number_box(width_px, limits, decimals, unit)
    box.setProperty("usual_limits", limits)
    box.setProperty("usual_decimals", decimals)
    leave_undo_keys_to_window(box)
    return box


class PhantomEditor(QWidget):
    """The tissue phantom's switch, values, sketch and warnings.

    Parameters
    ----------
    model : OpticalModel
        The design whose phantom is edited.

    Signals
    -------
    changed(object)
        The phantom or emitter was changed; the model is already updated. The argument is
        None, or a key naming the value changed, so that undo can treat a run of steps of one
        value as one (as ``FieldEditor.fields_changed``).
    refused(str)
        A change was refused; the argument says why.
    note(str)
        Something the user should know after a change, e.g. that clearing the phantom put
        back the source gap's medium.
    """

    changed = pyqtSignal(object)
    refused = pyqtSignal(str)
    note = pyqtSignal(str)

    def __init__(self, model: OpticalModel) -> None:
        super().__init__()
        self.model = model

        self.form = QFormLayout()
        self.form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        self.form.setVerticalSpacing(3)
        self.form.setHorizontalSpacing(8)
        # The phantom and emitter last switched off, put back when it is chosen again
        self.set_aside: tuple[TissuePhantom, Emitter | None] | None = None
        self.preset_box = drop_down(PRESET_BOX_WIDTH_PX)
        for key, phantom in PRESETS.items():
            self.preset_box.addItem(phantom.name, key)
        self.preset_box.setToolTip(PRESET_TIP)
        self.preset_box.currentIndexChanged.connect(self.on_preset_chosen)

        self.phantom_boxes: dict[str, QDoubleSpinBox] = {}
        for attribute, label, limits, decimals, unit, tip in PHANTOM_VALUES:
            box = _value_box(BOX_WIDTH_PX, limits, decimals, unit)
            if attribute in INFINITE_WHEN_ZERO:
                box.setSpecialValueText(NONE_TEXT)
            box.setToolTip(tip)
            box.valueChanged.connect(
                lambda value, attribute=attribute: self.set_phantom_value(attribute, value)
            )
            self.phantom_boxes[attribute] = box
            self.form.addRow(label, box)

        self.shape_box = drop_down(BOX_WIDTH_PX)
        for text, shape in SHAPES:
            self.shape_box.addItem(text, shape)
        self.shape_box.setToolTip("Emitter shape")
        self.shape_box.currentIndexChanged.connect(self.on_shape_chosen)
        self.form.addRow("Emitter", self.shape_box)
        self.size_label = QLabel("Radius")
        self.form.addRow(self.size_label, self._build_size_boxes())
        self.emitter_boxes: dict[str, QDoubleSpinBox] = {}
        for attribute, label, limits, tip in EMITTER_VALUES:
            box = _value_box(BOX_WIDTH_PX, limits, 1, " µm")
            box.setToolTip(tip)
            box.valueChanged.connect(
                lambda value, attribute=attribute: self.set_emitter_value(attribute, value)
            )
            self.emitter_boxes[attribute] = box
            self.form.addRow(label, box)

        self.sketch = PhantomSketch()
        # One paragraph per warning, whole and word-wrapped (scrolls past MAX_WARNING_LINES).
        self.warnings_area = WrappedLines()
        self.warnings_label = self.warnings_area.label
        self.warnings_label.setStyleSheet(f"color: {palette.WARNING_TEXT};")

        middle = QHBoxLayout()
        middle.setSpacing(10)
        form_column = QVBoxLayout()
        form_column.addLayout(self.form)
        form_column.addStretch(1)
        middle.addLayout(form_column)
        # Under the sketch, which gives up the height (beside the form there is none to spare
        # on a small laptop): the phantom's light through the design, filled in by the window
        self.results = PhantomResultsTable()
        picture_column = QVBoxLayout()
        picture_column.setSpacing(0)
        picture_column.addWidget(self.sketch, stretch=1)
        middle.addLayout(picture_column, stretch=1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 0)
        layout.setSpacing(4)
        top_row = QHBoxLayout()
        top_row.addWidget(QLabel("Preset"))
        top_row.addSpacing(8)
        top_row.addWidget(self.preset_box, 1)
        layout.addLayout(top_row)
        layout.addLayout(middle, stretch=1)
        self.rays_label = QLabel()  # what the unscattered rays fill, and their NA
        self.rays_label.setWordWrap(True)  # so that it never widens the window
        self.rays_label.setStyleSheet(f"color: {palette.TEXT_SECONDARY};")
        self.rays_label.setToolTip("The rays drawn, and used by the spot, PSF and other plots")
        layout.addWidget(self.rays_label)
        layout.addWidget(self.results)
        layout.addWidget(self.warnings_area)
        self.refresh()

    def _build_size_boxes(self) -> QStackedWidget:
        """The emitter's size: a radius for a disc, or two sides for a box, in one row whose
        boxes swap with the shape, so nothing below moves."""
        self.radius_box = _value_box(BOX_WIDTH_PX, (0.1, 5000.0), 1, " µm")
        self.radius_box.setToolTip("The disc's radius")
        self.radius_box.valueChanged.connect(
            lambda value: self.set_emitter_value("radius_um", value)
        )
        self.size_x_box = _value_box(HALF_BOX_WIDTH_PX, (0.1, 10000.0), 1)
        self.size_y_box = _value_box(HALF_BOX_WIDTH_PX, (0.1, 10000.0), 1)
        for box, attribute in ((self.size_x_box, "size_x_um"), (self.size_y_box, "size_y_um")):
            box.setToolTip("The box's side along " + attribute[5] + ", in µm")
            box.valueChanged.connect(
                lambda value, attribute=attribute: self.set_emitter_value(attribute, value)
            )
        sides = QWidget()
        row = QHBoxLayout(sides)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(3)
        row.addWidget(self.size_x_box)
        row.addWidget(QLabel("×"))
        row.addWidget(self.size_y_box)
        row.addStretch(1)
        self.size_stack = QStackedWidget()
        self.size_stack.addWidget(self.radius_box)
        self.size_stack.addWidget(sides)
        self.size_stack.addWidget(QWidget())  # a pencil beam has no size
        self.size_stack.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        return self.size_stack

    # ------------------------------------------------------------------ showing the design

    def showEvent(self, event: QShowEvent | None) -> None:  # noqa: N802 (Qt's name)
        """Catch up with the design, which is not followed while the page is hidden."""
        super().showEvent(event)
        self.refresh()

    def refresh_if_shown(self) -> None:
        """``refresh``, only while the page is in view (the window calls it once changes
        settle)."""
        if self.isVisible():
            self.refresh()

    def refresh(self) -> None:
        """Show the design's phantom and emitter, the sketch and the warnings, without these
        updates counting as edits."""
        state = self.model.state
        phantom = state.tissue_phantom
        in_use = phantom is not None
        shown = phantom if phantom is not None else PRESETS[DEFAULT_PRESET]
        emitter = emitter_in_use(state)
        widgets = [self.preset_box, *self.phantom_boxes.values(), self.shape_box]
        widgets += [self.radius_box, self.size_x_box, self.size_y_box]
        widgets += self.emitter_boxes.values()
        for widget in widgets:
            widget.blockSignals(True)

        self._show_preset(shown)
        for attribute, box in self.phantom_boxes.items():
            value = getattr(shown, attribute)
            show_value(box, 0.0 if math.isinf(value) else value)
        self._show_emitter(emitter)
        for widget in widgets:
            widget.blockSignals(False)

        self.sketch.show_phantom(
            shown,
            emitter,
            phantom_layout(state),
            in_use,
            default_emitter=state.emitter is None,
            ray_colour=wavelength_colours(state).get(shown.wavelength_nm) if in_use else None,
        )
        self.rays_label.setText(unscattered_rays_text(state))
        self.rays_label.setVisible(in_use)
        warnings = phantom_warnings(state)
        self.warnings_area.show_lines(warnings)

    def _show_preset(self, phantom) -> None:
        """Choose the phantom's preset in the drop-down, or a "custom" row named after it."""
        custom_row = self.preset_box.findData(CUSTOM)
        key = next((key for key, preset in PRESETS.items() if preset == phantom), None)
        if key is None:
            if custom_row < 0:
                self.preset_box.addItem(phantom.name, CUSTOM)
                custom_row = self.preset_box.findData(CUSTOM)
            self.preset_box.setItemText(custom_row, phantom.name)
            self.preset_box.setCurrentIndex(custom_row)
            self.preset_box.setToolTip(phantom.name)
            return
        self.preset_box.setToolTip(PRESET_TIP)
        if custom_row >= 0:
            self.preset_box.removeItem(custom_row)
        self.preset_box.setCurrentIndex(self.preset_box.findData(key))

    def _show_emitter(self, emitter: Emitter) -> None:
        """Show the emitter's shape and values; a pencil beam (set by a script) is offered
        only while it is the shape."""
        pencil_row = self.shape_box.findData(PENCIL[1])
        if emitter.shape == PENCIL[1] and pencil_row < 0:
            self.shape_box.addItem(*PENCIL)
        elif emitter.shape != PENCIL[1] and pencil_row >= 0:
            self.shape_box.removeItem(pencil_row)
        self.shape_box.setCurrentIndex(self.shape_box.findData(emitter.shape))
        shapes = [shape for _text, shape in SHAPES]
        self.size_stack.setCurrentIndex(
            shapes.index(emitter.shape) if emitter.shape in shapes else 2
        )
        self.size_label.setText("Size (µm)" if emitter.shape == "box" else "Radius")
        show_value(self.radius_box, emitter.radius_um)
        show_value(self.size_x_box, emitter.size_x_um)
        show_value(self.size_y_box, emitter.size_y_um)
        for attribute, box in self.emitter_boxes.items():
            show_value(box, getattr(emitter, attribute))

    # ------------------------------------------------------------------ user actions

    def _apply(self, change, undo_key: object) -> Any:
        """Make a change to the model, or report why it was refused; then show the design.
        Returns what the change returned (None if refused)."""
        try:
            result = change()
        except ValueError as error:
            self.refresh()
            self.refused.emit(str(error))
            return None
        self.refresh()
        self.changed.emit(undo_key)
        return result

    def _set_phantom(self, undo_key: object, preset: str | None = None, **values: Any) -> None:
        """``set_tissue_phantom``; what it says beyond the standing warnings, which the page
        shows anyway (e.g. a medium put back in the source gap), goes to ``note``."""
        said = self._apply(lambda: self.model.set_tissue_phantom(preset, **values), undo_key)
        self._say_news(said)

    def _say_news(self, said: list[str] | None) -> None:
        """Send ``note`` what ``set_tissue_phantom`` said beyond the standing warnings."""
        standing = phantom_warnings(self.model.state)
        news = [line for line in said or [] if line not in standing]
        if news:
            self.note.emit("; ".join(news))

    def switch_on(self) -> bool:
        """ "Tissue phantom" was chosen: put back the phantom and emitter last switched off in
        this session (Rob, 261209: switching away lost what he had typed), else the preset
        shown. Returns False if that was refused (``refused`` says why)."""
        if self.set_aside is None:
            key = self.preset_box.currentData() or DEFAULT_PRESET
            said = self._apply(lambda: self.model.set_tissue_phantom(key), None)
        else:
            phantom, emitter = self.set_aside
            said = self._apply(lambda: self._put_back(phantom, emitter), None)
        self._say_news(said)
        return said is not None

    def _put_back(self, phantom: TissuePhantom, emitter: Emitter | None) -> list[str]:
        """Give the design this phantom and emitter (None: the default one); returns what
        ``set_tissue_phantom`` said."""
        values = {
            key: getattr(phantom, key)
            for key in (
                "name",
                "scattering_length_um",
                "anisotropy_g",
                "refractive_index",
                "absorption_length_um",
                "wavelength_nm",
                "fresnel",
            )
        }
        said = self.model.set_tissue_phantom(None, **values)
        if emitter is not None:
            self.model.set_emitter(
                emitter.shape,
                size_x_um=emitter.size_x_um,
                size_y_um=emitter.size_y_um,
                radius_um=emitter.radius_um,
                thickness_um=emitter.thickness_um,
                depth_um=emitter.depth_um,
            )
        return said

    def switch_off(self) -> bool:
        """Beams or object points were chosen: take the phantom and emitter away, saying what
        became of the source gap's medium, and keep them aside for ``switch_on``. Returns False
        if that was refused."""
        state = self.model.state
        if state.tissue_phantom is not None:
            self.set_aside = (state.tissue_phantom, state.emitter)
        note = self._apply(self.model.clear_tissue_phantom, None)
        if note:
            self.note.emit(note)
        return note is not None

    def on_preset_chosen(self, _index: int) -> None:
        """Another preset was chosen (the "custom" row changes nothing)."""
        key = self.preset_box.currentData()
        if key == CUSTOM or self.model.state.tissue_phantom is None:
            return
        self._set_phantom(None, key)

    def set_phantom_value(self, attribute: str, value: float) -> None:
        """One of the phantom's boxes was changed; 0 in a length's box is none (infinite). A
        new wavelength scales a preset's scattering with it (#362)."""
        if attribute in INFINITE_WHEN_ZERO and value == 0.0:
            value = math.inf
        setting: dict[str, Any] = {attribute: value}
        phantom = self.model.state.tissue_phantom
        preset = None
        if attribute == "wavelength_nm" and phantom is not None:
            preset = preset_of(phantom)
        self._set_phantom(("tissue phantom", attribute), preset, **setting)

    def on_shape_chosen(self, _index: int) -> None:
        """Another emitter shape was chosen."""
        shape = self.shape_box.currentData()
        self._apply(lambda: self.model.set_emitter(shape), ("emitter", "shape"))

    def set_emitter_value(self, attribute: str, value: float) -> None:
        """One of the emitter's boxes was changed."""
        setting: dict[str, Any] = {attribute: value}
        self._apply(lambda: self.model.set_emitter(**setting), ("emitter", attribute))
