"""The context bar's page for the fields, shown while nothing is selected (and with "Add field").

What it holds follows the kind of light:

- beams: a drop-down of the fields, then width, angle and offset. With scanners on the bench
  (which set the angle and offset, and allow one wavelength: #487) the angle and offset are
  not shown: a wavelength box takes their place (they share one slot, as wide as the wider, so
  that nothing moves), and the width ends at the scanners' rated beam. The drop-down then names
  each field by its scan angles (#645), and takes the room it needs from that slot;
- object points: the drop-down, then height y and NA;
- a light guide: the profile (Gaussian or uniform), what it draws (cones or beams), then core
  diameter and NA;
- a tissue phantom: scattering length, the emitter's thickness and depth.

The drop-down picks the field being edited (the design's selected field, as in the field
editor) or "All fields" (``raycrafter.core.all_fields`` says what a value then means). The
phantom's boxes make their changes through the phantom editor, so both behave alike.
"""

from __future__ import annotations

import math
from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QDoubleSpinBox, QStackedWidget, QWidget

from raycrafter.core import all_fields, scanners
from raycrafter.core.analysis import StopSetValues
from raycrafter.core.field_names import field_title
from raycrafter.core.model import OpticalModel
from raycrafter.core.phantom_settings import emitter_in_use
from raycrafter.gui.bar_controls import (
    BOX_HEIGHT_PX,
    RIGHT_ALIGNED,
    drop_down,
    group,
    number_box,
    page_row,
)
from raycrafter.gui.field_controls import (
    BEAM_CONTROLS,
    GUIDE_CONTROLS,
    GUIDE_PREFIX,
    GUIDE_RAYS,
    GUIDE_RAYS_TIP,
    OBJECT_POINT_CONTROLS,
    PROFILES,
    STOP_SET_ATTRIBUTES,
    WAVELENGTH_CONTROL,
    ValueControl,
    show_slider_value,
    width_cap,
)
from raycrafter.gui.phantom_editor import (
    EMITTER_VALUES,
    INFINITE_WHEN_ZERO,
    NONE_TEXT,
    PHANTOM_VALUES,
    PhantomEditor,
    show_value,
)
from raycrafter.gui.scaled_slider import ScaledSlider
from raycrafter.gui.undo_keys import leave_undo_keys_to_window

ALL_FIELDS = -1  # the drop-down's data for "All fields"
FIELD_BOX_WIDTH_PX = 104
PROFILE_BOX_WIDTH_PX = 100
RAYS_BOX_WIDTH_PX = 84  # holds "Cones" and "Beams"
SLIDER_WIDTH_PX = 80
VALUE_BOX_WIDTH_PX = 104  # holds "-100.00 mm", with room for Linux's wider serif
WAVELENGTH_BOX_WIDTH_PX = 84  # holds "2000 nm"
PHANTOM_BOX_WIDTH_PX = 112  # holds "5000.00 µm", in Linux's wider serif too

# Each value's attribute, the label before it on the bar, and the unit in its box
BEAM_VALUES = [("diameter_mm", "width =", " mm"), ("angle_deg", "angle =", "°"),
               ("offset_mm", "y offset =", " mm")]  # fmt: skip
POINT_VALUES = [("height_y_mm", "y =", " mm"), ("numerical_aperture", "NA =", "")]
GUIDE_VALUES = [("guide_diameter_mm", "core Ø =", " mm"), ("guide_numerical_aperture", "NA =", "")]
CONTROLS: dict[str, ValueControl] = {
    control.attribute: control for control in BEAM_CONTROLS + OBJECT_POINT_CONTROLS + GUIDE_CONTROLS
}
SCAN_SET_BOXES = ("angle_deg", "offset_mm")  # the beam values the scanners set
SCANNERS_TIP = "Set by the scanners"
STOP_TIP = "Set by the aperture stop, which the fields fill"


class FieldSettings(QWidget):
    """The fields' main values, on the context bar.

    Parameters
    ----------
    model : OpticalModel
        The bench whose fields are edited.
    phantom_editor : PhantomEditor
        The field editor's page for the tissue phantom, which makes the phantom's changes.

    Signals
    -------
    changed(object)
        A field or the light guide was changed (the model is already updated), or another
        field picked. The argument is None, or a key naming the value changed, so that undo can
        treat a run of small steps as one.
    drag_finished
        A slider was released.
    refused(str)
        A change was refused; the argument says why.
    """

    changed = pyqtSignal(object)
    drag_finished = pyqtSignal()
    refused = pyqtSignal(str)

    def __init__(self, model: OpticalModel, phantom_editor: PhantomEditor) -> None:
        super().__init__()
        self.model = model
        self.phantom_editor = phantom_editor
        self.all_chosen = False
        # The fields' spread of angle or height while "All fields" edits it, and of which
        # design's state it is (see ``all_fields.field_spread``)
        self.spreads: dict[str, tuple[int, all_fields.FieldSpread]] = {}
        layout = page_row(self)

        self.field_box = drop_down(FIELD_BOX_WIDTH_PX)
        self.field_box.setObjectName("fieldSelector")
        # Left-aligned, its first letter in line with the side view's y axis (Rob, 261221): the
        # box's left padding is set in style.py to put it there.
        self.field_box.set_text_alignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        self.field_box.setToolTip("The field to change")
        self.field_box.list_shows_whole_entries = True  # mirrors' names can be long (#645)
        self.field_box.activated.connect(self._on_field_chosen)
        layout.addWidget(self.field_box)
        self.profile_box = drop_down(PROFILE_BOX_WIDTH_PX)
        for text, profile in PROFILES:
            self.profile_box.addItem(text, profile)
        self.profile_box.setToolTip("Beam profile")
        self.profile_box.activated.connect(self._on_profile_chosen)
        layout.addWidget(self.profile_box)
        # What a light guide draws: cones from points of its core, or beams across it
        self.rays_box = drop_down(RAYS_BOX_WIDTH_PX)
        for text, rays in GUIDE_RAYS:
            self.rays_box.addItem(text, rays)
        self.rays_box.setToolTip(GUIDE_RAYS_TIP)
        self.rays_box.activated.connect(self._on_rays_chosen)
        layout.addWidget(self.rays_box)

        self.sliders: dict[str, ScaledSlider] = {}
        self.boxes: dict[str, QDoubleSpinBox] = {}
        self.groups: dict[str, list[QWidget]] = {"beams": [], "points": [], "guide": []}
        for kind, values in (
            ("beams", BEAM_VALUES),
            ("points", POINT_VALUES),
            ("guide", GUIDE_VALUES),
        ):
            for attribute, label, suffix in values:
                slider = self._build_slider(attribute, suffix)
                if kind == "beams" and attribute in SCAN_SET_BOXES:
                    continue  # in the beams' own slot, below
                holder = group(label, slider)
                self.groups[kind].append(holder)
                layout.addWidget(holder)
        self._build_beam_slot(layout)
        self.groups["phantom"] = self._build_phantom_groups()
        for holder in self.groups["phantom"]:
            layout.addWidget(holder)

    # ------------------------------------------------------------------ building

    def _build_beam_slot(self, layout) -> None:
        """The slot after a beam's width: its angle and offset, or with scanners (which set
        those) the wavelength. A stack is as wide as its wider page, so changing page moves
        nothing."""
        self.beam_slot = QStackedWidget()
        free_page, scanning_page = QWidget(), QWidget()
        free_row, scanning_row = page_row(free_page), page_row(scanning_page)
        for attribute, label, _suffix in BEAM_VALUES:
            if attribute in SCAN_SET_BOXES:
                free_row.addWidget(group(label, self.sliders[attribute]))
        free_row.addStretch(1)
        low, high = WAVELENGTH_CONTROL.box_range
        self.wavelength_box = number_box(WAVELENGTH_BOX_WIDTH_PX, (low, high), 0, " nm")
        self.wavelength_box.setSingleStep(WAVELENGTH_CONTROL.step)
        self.wavelength_box.setToolTip("Wavelength")
        leave_undo_keys_to_window(self.wavelength_box)
        self.wavelength_box.valueChanged.connect(self.set_wavelength)
        scanning_row.addWidget(group("λ =", self.wavelength_box))
        scanning_row.addStretch(1)
        self.beam_slot.addWidget(free_page)
        self.beam_slot.addWidget(scanning_page)
        self.groups["beams"].append(self.beam_slot)
        layout.addWidget(self.beam_slot)

    def _build_slider(self, attribute: str, suffix: str) -> ScaledSlider:
        control = CONTROLS[attribute]
        slider = control.make_slider(SLIDER_WIDTH_PX, VALUE_BOX_WIDTH_PX)
        slider.box.setSuffix(suffix)
        slider.box.setFixedHeight(BOX_HEIGHT_PX)
        slider.box.setAlignment(RIGHT_ALIGNED)
        slider.box.setKeyboardTracking(False)  # a number being typed is applied once, when done
        slider.value_changed.connect(
            lambda value, attribute=attribute: self.set_value(attribute, value)
        )
        slider.drag_finished.connect(self.drag_finished.emit)
        self.sliders[attribute] = slider
        return slider

    def _build_phantom_groups(self) -> list[QWidget]:
        """A box each for the scattering length and the emitter's thickness and depth."""
        limits = {attribute: entry for attribute, _label, entry, *_rest in PHANTOM_VALUES}
        emitter_limits = {attribute: entry for attribute, _label, entry, _tip in EMITTER_VALUES}
        holders = []
        for attribute, label, entry, decimals, tip in (
            ("scattering_length_um", "scattering =", limits, 2, "Scattering length l_s"),
            ("thickness_um", "thickness =", emitter_limits, 1, "Emitter thickness"),
            ("depth_um", "depth =", emitter_limits, 1, "Emitter depth"),
        ):
            box = number_box(PHANTOM_BOX_WIDTH_PX, entry[attribute], decimals, " µm")
            box.setProperty("usual_limits", entry[attribute])
            box.setProperty("usual_decimals", decimals)
            if attribute in INFINITE_WHEN_ZERO:
                box.setSpecialValueText(NONE_TEXT)
            box.setToolTip(tip)
            leave_undo_keys_to_window(box)
            box.valueChanged.connect(
                lambda value, attribute=attribute: self.set_phantom_value(attribute, value)
            )
            self.boxes[attribute] = box
            holders.append(group(label, box))
        return holders

    # ------------------------------------------------------------------ showing

    def light_kind(self) -> str:
        """Which of the page's sets of controls the design's light calls for."""
        state = self.model.state
        if state.tissue_phantom is not None:
            return "phantom"
        if state.light_guide is not None:
            return "guide"
        return "points" if state.has_finite_object else "beams"

    def refresh(self, stop_values: StopSetValues | None = None) -> None:
        """Show the design's values without these updates counting as edits.

        ``stop_values``: what the aperture stop sets for the selected field, if the fields
        fill it; those controls are greyed out and show these.
        """
        kind = self.light_kind()
        wanted = [(holder, each == kind) for each, held in self.groups.items() for holder in held]
        wanted += [
            (self.field_box, kind in ("beams", "points")),
            (self.profile_box, kind == "guide"),
            (self.rays_box, kind == "guide"),
        ]
        # Hide before showing: with two kinds' controls up at once, even for a moment, the bar
        # keeps the wider size and pushes "Lock focus" off.
        for widget, shown in sorted(wanted, key=lambda entry: entry[1]):
            widget.setVisible(shown)
        if kind == "phantom":
            self._show_phantom()
            return
        state = self.model.state
        if kind == "guide":
            assert state.light_guide is not None
            self.profile_box.setCurrentIndex(self.profile_box.findData(state.beam_profile))
            self.rays_box.setCurrentIndex(self.rays_box.findData(state.light_guide.rays))
            for attribute, _label, _suffix in GUIDE_VALUES:
                value = getattr(state.light_guide, attribute.removeprefix(GUIDE_PREFIX))
                self._show(attribute, value)
            return
        self._list_fields()
        light = state.selected_field
        scanning = kind == "beams" and scanners.has_scanners(state)
        self._share_room(scanning)
        self.beam_slot.setCurrentIndex(1 if scanning else 0)
        if scanning:
            self.wavelength_box.blockSignals(True)
            self.wavelength_box.setValue(light.wavelength_nm)
            self.wavelength_box.blockSignals(False)
        for attribute, _label, _suffix in BEAM_VALUES if kind == "beams" else POINT_VALUES:
            scanned = scanners.sets_value(state, attribute)  # greyed out, with its room kept
            calculated = None
            if state.fields_fill_stop and attribute in STOP_SET_ATTRIBUTES:
                calculated = None if stop_values is None else getattr(stop_values, attribute)
            if calculated is not None:
                value = calculated
            elif self.all_chosen:
                value = all_fields.shown_value(state, attribute, self._spread(attribute))
            else:
                value = getattr(light, attribute)
            self._show(attribute, value, width_cap(attribute, state))
            slider = self.sliders[attribute]
            slider.setEnabled(not scanned and calculated is None)
            tip = SCANNERS_TIP if scanned else ""
            tip = tip or (STOP_TIP if calculated is not None else "")
            slider.setToolTip(tip)

    def _show(self, attribute: str, value: float, cap: float | None = None) -> None:
        slider = self.sliders[attribute]
        if not slider.is_dragging():  # the handle stays where the mouse has it
            show_slider_value(slider, CONTROLS[attribute], value, cap)

    def _list_fields(self) -> None:
        state = self.model.state
        several = len(state.fields) > 1
        if not several:
            self.all_chosen = False  # the one field is shown by name
        self.field_box.setEnabled(several)  # nothing to choose between
        self.field_box.blockSignals(True)
        self.field_box.clear()
        self.field_box.addItem("All fields", ALL_FIELDS)
        for index in range(len(state.fields)):
            self.field_box.addItem(field_title(state, index), index)
        chosen = ALL_FIELDS if self.all_chosen else state.selected_field_index
        self.field_box.setCurrentIndex(self.field_box.findData(chosen))
        self.field_box.blockSignals(False)

    def _share_room(self, scanning: bool) -> None:
        """With scanners, make the drop-down wide enough for the fields' names with their scan
        angles, and the beams' slot, which then holds only the wavelength, narrower by as much:
        the bar stays as wide, and picking a field moves nothing, as all have the same room."""
        slot_px = self.beam_slot.sizeHint().width()
        field_px = FIELD_BOX_WIDTH_PX
        if scanning:
            scanning_page = self.beam_slot.widget(1)
            assert scanning_page is not None
            most_px = field_px + slot_px - scanning_page.sizeHint().width()
            field_px = min(max(field_px, self.field_box.width_for_entries()), most_px)
        slot_px -= field_px - FIELD_BOX_WIDTH_PX
        # The one that shrinks first: the bar must not be wider even for a moment
        if field_px > self.field_box.width():
            self.beam_slot.setFixedWidth(slot_px)
            self.field_box.setFixedWidth(field_px)
        else:
            self.field_box.setFixedWidth(field_px)
            self.beam_slot.setFixedWidth(slot_px)

    def _show_phantom(self) -> None:
        state = self.model.state
        phantom, emitter = state.tissue_phantom, emitter_in_use(state)
        assert phantom is not None
        for attribute, box in self.boxes.items():
            owner = phantom if attribute == "scattering_length_um" else emitter
            value = getattr(owner, attribute)
            box.blockSignals(True)
            show_value(box, 0.0 if math.isinf(value) else value)
            box.blockSignals(False)

    def is_dragging(self) -> bool:
        """True while the mouse holds one of the sliders."""
        return any(slider.is_dragging() for slider in self.sliders.values())

    def end_drag(self) -> None:
        """Let go of the slider held, as a release of the mouse does."""
        for slider in self.sliders.values():
            slider.end_drag()

    # ------------------------------------------------------------------ changing

    def _spread(self, attribute: str) -> all_fields.FieldSpread | None:
        """The spread of a value that "All fields" scales, remembered while it holds."""
        if attribute not in all_fields.SCALED_ATTRIBUTES:
            return None
        state = self.model.state
        owner, previous = self.spreads.get(attribute, (0, None))
        values = [getattr(light, attribute) for light in state.fields]
        spread = all_fields.field_spread(values, previous if owner == id(state) else None)
        self.spreads[attribute] = (id(state), spread)
        return spread

    def set_value(self, attribute: str, value: float) -> None:
        """A slider or box changed: apply it, or say why not and show the value as it is."""
        state = self.model.state
        try:
            if attribute.startswith(GUIDE_PREFIX):
                setting: dict[str, Any] = {attribute.removeprefix(GUIDE_PREFIX): value}
                self.model.set_light_guide(**setting)
                key: tuple = ("light guide", attribute)
            elif self.all_chosen:
                self.model.set_all_fields(attribute, value, self._spread(attribute))
                key = ("field", "all", attribute)
            else:
                index = state.selected_field_index
                self.model.set_field_value(index, attribute, value)
                key = ("field", index, attribute)
        except ValueError as error:
            self.refresh()
            self.refused.emit(str(error))
            return
        self.changed.emit(key)

    def set_wavelength(self, value: float) -> None:
        """The wavelength box (with scanners): the light's one wavelength changes."""
        index = self.model.state.selected_field_index
        try:
            self.model.set_field_value(index, "wavelength_nm", value)  # all fields share it
        except ValueError as error:
            self.refresh()
            self.refused.emit(str(error))
            return
        self.changed.emit(("field", "wavelength"))

    def set_phantom_value(self, attribute: str, value: float) -> None:
        """One of the phantom's boxes changed."""
        if attribute == "scattering_length_um":
            self.phantom_editor.set_phantom_value(attribute, value)
        else:
            self.phantom_editor.set_emitter_value(attribute, value)
        self._show_phantom()  # as it is, had the change been refused

    def _on_field_chosen(self, position: int) -> None:
        data = self.field_box.itemData(position)
        self.all_chosen = data == ALL_FIELDS
        self.spreads.clear()
        if not self.all_chosen:
            self.model.select_field(data)
        self.refresh()
        self.changed.emit(None)

    def _on_rays_chosen(self, position: int) -> None:
        try:
            self.model.set_light_guide(rays=self.rays_box.itemData(position))
        except ValueError as error:
            self.refresh()
            self.refused.emit(str(error))
            return
        self.changed.emit(("light guide", "rays"))

    def _on_profile_chosen(self, position: int) -> None:
        try:
            self.model.set_beam_profile(self.profile_box.itemData(position))
        except ValueError as error:
            self.refresh()
            self.refused.emit(str(error))
            return
        self.changed.emit(None)
