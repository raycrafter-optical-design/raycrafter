"""How the field editor (``raycrafter.gui.field_editor``) shows the design: its fields in the list
and the boxes, the light kind, the colours, the beam profile, the rows the stop or the scanners
set, and the stop box, for ``FieldEditor`` to inherit.
"""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import (
    QStandardItemModel,
)
from PyQt6.QtWidgets import (
    QLabel,
    QListWidgetItem,
)

from raycrafter.core import scanners
from raycrafter.core.analysis import StopSetValues
from raycrafter.core.beam_profile import fill_factor_applies, is_gaussian
from raycrafter.core.field_colours import (
    AUTOMATIC,
    available_rules,
    field_colours,
    wavelength_colours,
)
from raycrafter.core.light_guide import cone_half_angle_deg
from raycrafter.core.materials import material_label
from raycrafter.core.plot_geometry import field_name
from raycrafter.core.state import (
    AnyField,
    BeamField,
    ObjectPoint,
    OpticalState,
)
from raycrafter.core.stop import stop_index
from raycrafter.gui.field_controls import (
    BEAMS_ONLY_TIP,
    GUIDE_LIGHT,
    PAIRED_ROWS,
    PHANTOM_LIGHT,
    QWIDGETSIZE_MAX,
    SCAN_LOCKED_ATTRIBUTES,
    SCANNERS_SET_TIP,
    STOP_SET_ATTRIBUTES,
    automatic_colour_text,
    colour_rule_text,
    colour_swatch,
    control_value,
    controls_of,
    show_slider_value,
    width_cap,
)
from raycrafter.gui.field_table import (
    BEAM_HEADINGS,
    GUIDE_HEADINGS,
    OBJECT_POINT_HEADINGS,
    TABLE_ATTRIBUTES,
)


def _list_name(state: OpticalState, index: int) -> str:
    """A field's name in the list; with scanning mirrors part way along the path (#375) a
    field is a scan position, and its angles follow the name."""
    scan = scanners.scan_label(state, state.fields[index])
    return f"{field_name(index)}  {scan}" if scan else field_name(index)


# The attributes and methods this mixin uses are FieldEditor's: to the type checker its base is
# ``Any``, so that it takes them on trust.
_FieldEditorPart: Any = object


class FieldEditorDisplay(_FieldEditorPart):
    """Filling the field editor's controls from the design; changes nothing in it."""

    def refresh(self) -> None:
        """Rebuild the list from the model, select the model's selected field, fill the form."""
        state = self.model.state
        self.field_list.blockSignals(True)
        self.field_list.clear()
        for index in range(len(state.fields)):
            self.field_list.add_row(_list_name(state, index))
        self.field_list.setCurrentRow(state.selected_field_index)
        self.field_list.blockSignals(False)

        self.colour_rule_box.blockSignals(True)
        self.colour_rule_box.clear()
        self.colour_rule_box.addItem(automatic_colour_text(state), AUTOMATIC)
        for rule in available_rules(state):
            self.colour_rule_box.addItem(colour_rule_text(rule, state.has_finite_object), rule)
        self.colour_rule_box.blockSignals(False)

        self.show_ray_count()
        self.update_remove_button()
        self.fill_form(state.selected_field)

    def fill_form(self, light: AnyField) -> None:
        """Show a field's kind, values and colour, without these updates counting as edits.

        Only the rows for the field's kind are shown. A field loaded from a file or set by a
        script may lie outside a box's usual range. Qt would silently clamp it, so the box
        would show a value the model does not have; instead the box's range is widened to
        include it.
        """
        state = self.model.state
        self.show_light_kind(isinstance(light, ObjectPoint))
        shown = controls_of(light, state)
        shown_attributes = {control.attribute for control in shown}
        for attribute, slider in self.value_sliders.items():
            # The table's values are typed in the table (#454): their boxes stay, hidden, for
            # their limits and for the context bar's and the end view's edits.
            in_table = attribute in TABLE_ATTRIBUTES and state.light_guide is None
            if attribute not in PAIRED_ROWS:
                self.form.setRowVisible(slider, attribute in shown_attributes and not in_table)
        for attribute, (row_name, _text) in PAIRED_ROWS.items():
            self.form.setRowVisible(self.paired_rows[row_name], attribute in shown_attributes)
        self._hide_scan_set_rows(shown_attributes)
        for control in shown:
            slider = self.value_sliders[control.attribute]
            cap = width_cap(control.attribute, state)
            show_slider_value(slider, control, control_value(control, light, state), cap)
        self.show_colours()
        self.show_profile()
        self.show_field_rows()
        self.show_guide()
        self.fit_list_height()
        self._arrange()

    def _hide_scan_set_rows(self, shown_attributes: set[str]) -> None:
        """With scanners (which set the angle and offset) the offset row is not shown, but it
        keeps its room, so that nothing else moves: its row stays in the form, and what is in
        it (the label, the "x" and "y" and the boxes) is hidden with its size kept. (A hidden row
        widget would be dropped from the form's sizes.) Without scanners it is as ``fill_form``
        left it."""
        scanning = scanners.has_scanners(self.model.state)
        # A light with no offset (a light guide, object points) has the whole row hidden: its
        # label must not be shown again here, or it lands on top of the next row's.
        row_shown = "offset_mm" in shown_attributes
        row = self.paired_rows["offset"]
        form_label = self.form.labelForField(row)
        assert isinstance(form_label, QLabel)
        contents = [
            form_label,
            *row.findChildren(QLabel, options=Qt.FindChildOption.FindDirectChildrenOnly),
            self.value_sliders["offset_x_mm"],
            self.value_sliders["offset_mm"],
        ]
        for widget in contents:
            policy = widget.sizePolicy()
            policy.setRetainSizeWhenHidden(True)  # harmless while it is shown
            widget.setSizePolicy(policy)
            widget.setVisible(row_shown and not scanning)
        self.form.invalidate()  # or it would keep the sizes it worked out before

    def show_guide(self) -> None:
        """With a light guide, its drawing below the ray controls, its wavelengths in place of the
        list of fields, and no colour to pick for one field (its colours are its
        wavelengths'); otherwise the list."""
        state = self.model.state
        guide = state.light_guide
        self.list_stack.setCurrentIndex(0 if guide is None else 1)
        if self.light_row.indexOf(self.field_actions) < 0:
            self.light_row.addWidget(self.field_actions)
        self.field_actions.setVisible(state.tissue_phantom is None)
        self.list_panel.setVisible(state.tissue_phantom is None)
        self.fibre_sketch.setVisible(guide is not None)
        self.guide_rays_box.setVisible(guide is not None)
        if guide is not None:
            self.guide_rays_box.blockSignals(True)
            self.guide_rays_box.setCurrentIndex(self.guide_rays_box.findData(guide.rays))
            self.guide_rays_box.blockSignals(False)
        for widget in (self.hue_strip, self.wheel_button):
            widget.setEnabled(guide is None)
        if guide is None:
            return
        wavelengths = list(wavelength_colours(state).items())
        chosen = set(self.selected_guide_wavelengths())
        self.guide_wavelength_list.clear()
        for nm, colour in wavelengths:
            item = QListWidgetItem(f"{nm:g} nm")
            item.setSizeHint(QSize(0, max(21, self.field_list.fontMetrics().height() + 4)))
            item.setIcon(colour_swatch(colour))
            item.setData(Qt.ItemDataRole.UserRole, nm)
            self.guide_wavelength_list.addItem(item)
            item.setSelected(nm in chosen)
        self.update_remove_button()
        first_nm = wavelengths[0][0]
        self.fibre_sketch.show_guide(
            guide.diameter_mm,
            guide.numerical_aperture,
            cone_half_angle_deg(state, first_nm),
            material_label(state.medium_at_source()),
            wavelengths,
        )

    def selected_guide_wavelengths(self) -> list[float]:
        """The wavelengths picked in the light guide's list (nm)."""
        items = self.guide_wavelength_list.selectedItems()
        return [item.data(Qt.ItemDataRole.UserRole) for item in items]

    def show_light_kind(self, finite_object: bool) -> None:
        """Show the "Light" switch on beams, object points or the design's tissue phantom, and
        the fields' values or the phantom's controls under it, without emitting a change."""
        phantom = self.model.state.tissue_phantom is not None
        guide = self.model.state.light_guide is not None
        self.light_kind_box.blockSignals(True)
        kind = PHANTOM_LIGHT if phantom else GUIDE_LIGHT if guide else finite_object
        self.light_kind_box.setCurrentIndex(self.light_kind_box.findData(kind))
        self.light_kind_box.blockSignals(False)
        self.show_light_kinds_allowed()
        self.light_shown.emit()
        self.values_stack.setCurrentIndex(1 if phantom else 0)
        self.list_panel.setVisible(not phantom)
        self.set_values_height()

    def show_light_kinds_allowed(self) -> None:
        """With scanners on the bench the light is beams only (#487): grey out the other kinds
        in the "Light" switch, so that they cannot be chosen."""
        scanning = scanners.has_scanners(self.model.state)
        model = self.light_kind_box.model()
        assert isinstance(model, QStandardItemModel)
        for row in range(self.light_kind_box.count()):
            item = model.item(row)
            if item is None:
                continue
            allowed = not scanning or not self.light_kind_box.itemData(row)  # False: beams
            item.setEnabled(allowed)
            item.setToolTip("" if allowed else BEAMS_ONLY_TIP)

    def set_values_height(self) -> None:
        """Let the values take the room their layout needs (no less: a set height would squeeze
        rows together when a font is larger), and any to spare, which the drawing takes."""
        self.values_stack.setMinimumHeight(0)
        self.values_stack.setMaximumHeight(QWIDGETSIZE_MAX)
        self.values_stack.updateGeometry()

    def follow_phantom(self) -> None:
        """Once changes settle: a script or an agent may have set or cleared the phantom or
        the light guide, so show the switch and the page as the design has them, and the
        phantom's values."""
        shown = self.light_kind_box.currentData()
        state = self.model.state
        if (shown == GUIDE_LIGHT) != (state.light_guide is not None):
            self.refresh()  # the guide's rows, not the points'
        elif state.light_guide is not None and not self.is_dragging():
            self.fill_form(state.selected_field)  # a script may have changed its core or NA
        self.show_light_kind(state.has_finite_object)
        self.phantom_editor.refresh_if_shown()

    def show_colours(self) -> None:
        """Show the fields' colours in the list, the hue strip and "Colour by"."""
        state = self.model.state
        colours = field_colours(state)
        for index, colour in enumerate(colours):
            item = self.field_list.item(index)
            if item is not None:
                item.setIcon(colour_swatch(colour))
        self.hue_strip.show_colour(colours[state.selected_field_index])
        self.wheel_button.setIcon(colour_swatch(colours[state.selected_field_index]))
        if state.light_guide is not None:
            headings = GUIDE_HEADINGS
        elif state.has_finite_object:
            headings = OBJECT_POINT_HEADINGS
        else:
            headings = BEAM_HEADINGS
        for label, heading in zip(self.column_labels, headings, strict=True):
            # The scanners set the angle: no column to show (it keeps its room)
            label.setText("" if heading == "Angle" and scanners.has_scanners(state) else heading)
        self.field_list.viewport().update()
        self.field_sketch.show_field(state.has_finite_object, colours[state.selected_field_index])
        self.colour_rule_box.blockSignals(True)
        automatic_row = self.colour_rule_box.findData(AUTOMATIC)
        self.colour_rule_box.setItemText(automatic_row, automatic_colour_text(state))
        shown = AUTOMATIC if state.colour_rule_automatic else state.colour_rule
        self.colour_rule_box.setCurrentIndex(self.colour_rule_box.findData(shown))
        self.colour_rule_box.blockSignals(False)

    def _scan_labels_changed(self) -> bool:
        """True if the list's names no longer show the fields' scan angles (#375)."""
        state = self.model.state
        return any(
            self.field_list.item(index).text() != _list_name(state, index)
            for index in range(len(state.fields))
        )

    def update_remove_button(self) -> None:
        """ "-" works only when something is selected and at least one would remain: a field,
        or with a light guide a wavelength."""
        state = self.model.state
        if state.light_guide is not None:
            selected_count = len(self.guide_wavelength_list.selectedItems())
            count = self.guide_wavelength_list.count()
        else:
            selected_count = len(self.field_list.selectedIndexes())
            count = len(state.fields)
        # Scanning mirrors part way along the path make the fields.
        mirrored = scanners.has_scanners(state)
        self.remove_button.setEnabled(0 < selected_count < count and not mirrored)

    def is_dragging(self) -> bool:
        """True while the mouse holds a slider, source sketch handle or hue strip."""
        sliders = list(self.value_sliders.values())
        return (
            self.field_sketch.is_dragging()
            or self.hue_strip.is_dragging()
            or any(slider.is_dragging() for slider in sliders)
        )

    def end_drag(self) -> None:
        """Let go of whichever of them is held, as a release of the mouse does."""
        self.field_sketch.end_drag()
        self.hue_strip.end_drag()
        for slider in self.value_sliders.values():
            slider.end_drag()

    def show_profile(self) -> None:
        """Show the beam profile; object points, which are uniform, have none to choose, unless
        they are a light guide's."""
        state = self.model.state
        self.profile_box.blockSignals(True)
        self.profile_box.setCurrentIndex(self.profile_box.findData(state.beam_profile))
        self.profile_box.blockSignals(False)
        self.profile_box.setVisible(not state.has_finite_object or state.light_guide is not None)
        self.fill_box.blockSignals(True)
        self.fill_box.setValue(state.gaussian_fill_factor)
        self.fill_box.blockSignals(False)
        self.fill_group.setVisible(is_gaussian(state))
        self.fill_group.setEnabled(fill_factor_applies(state))  # greyed on a scanned beam
        self.polarisation_row.show_source(state.source_polarisation)
        self.power_row.show_power(state.source_power_mw)
        self.power_row.setVisible(not state.has_finite_object)  # the light on a target is a beam's

    def show_field_rows(self) -> None:
        """Show the list, the buttons and the values that the scanners set, greyed out. Cheap
        enough for every redraw."""
        state = self.model.state
        if self.field_list.count() != len(state.fields) or self._scan_labels_changed():
            self.refresh()  # the scan made or removed beams, or turned them
            return
        if self.field_list.currentRow() != state.selected_field_index:
            self.field_list.blockSignals(True)
            self.field_list.setCurrentRow(state.selected_field_index)
            self.field_list.blockSignals(False)
        self.show_scan_set_values()
        self.show_round_across_beam()
        self.show_tilt_in_x()
        self.show_vignetting()
        self.add_button.setEnabled(not scanners.has_scanners(state))
        guide = state.light_guide is not None
        self.add_button.setToolTip(
            "Add a wavelength" if guide else "Add a field: a copy of the selected one"
        )
        self.remove_button.setToolTip(
            "Remove the selected wavelengths" if guide else "Remove the selected fields"
        )
        # One wavelength while scanning: it is changed in the table, not chosen as a list
        self.wavelengths_button.setEnabled(not scanners.has_scanners(state))
        self.wavelengths_button.setToolTip(
            "One wavelength while scanning"
            if scanners.has_scanners(state)
            else "Choose wavelengths"
        )
        self.update_remove_button()
        self._arrange()

    def show_scan_set_values(self) -> None:
        """Grey out the beam's angle and offsets while the scanners set them (#487); the boxes
        keep their room."""
        state = self.model.state
        locked = [
            attribute for attribute in self.value_sliders if scanners.sets_value(state, attribute)
        ]
        for attribute in SCAN_LOCKED_ATTRIBUTES:
            slider = self.value_sliders[attribute]
            if attribute in locked:
                slider.setEnabled(False)
                slider.setToolTip(SCANNERS_SET_TIP)
                self._scan_locked.add(attribute)
            elif attribute in self._scan_locked:
                # Enabled again; the stop's code greys the offset in y out if it sets it.
                self._scan_locked.discard(attribute)
                slider.setEnabled(True)
                slider.setToolTip("")

    def show_tilt_in_x(self) -> None:
        """Say so when the selected beam leans to the side (x); the angle slider is for y. Its
        offset in x has a row of its own."""
        light = self.model.state.selected_field
        leans = isinstance(light, BeamField) and light.angle_x_deg != 0.0
        if isinstance(light, BeamField) and leans:
            self.tilt_x_label.setText(f"Also in x: angle {light.angle_x_deg:+.3f}°")
        self.form.setRowVisible(self.tilt_x_label, leans)

    def show_vignetting(self) -> None:
        """Show the selected beam's vignetting factors, if it has any: read only (#222)."""
        light = self.model.state.selected_field
        factors = light.vignetting if isinstance(light, BeamField) else None
        shown = factors is not None and not factors.is_default
        if factors is not None and shown:
            self.vignetting_label.setText(
                "Vignetting factors (from the file): "
                f"VDX {factors.decenter_x:+.4g}, VDY {factors.decenter_y:+.4g}, "
                f"VCX {factors.compress_x:.4g}, VCY {factors.compress_y:.4g}, "
                f"VAN {factors.angle_deg:.4g}°"
            )
        self.form.setRowVisible(self.vignetting_label, shown)

    def show_round_across_beam(self) -> None:
        """Show the "Round across the beam" box for the selected beam: only beams have it, and
        not while the fields fill the stop, which sets the beams. While
        they fill the stop, show the fraction of it they fill instead."""
        state = self.model.state
        light = state.selected_field
        # Another row takes its place while the stop sets the beams.
        filling = state.fields_fill_stop
        self.fill_fraction_row.setVisible(filling)
        self.fill_fraction_box.blockSignals(True)
        self.fill_fraction_box.setValue(round(state.stop_fill_fraction * 100))
        self.fill_fraction_box.blockSignals(False)
        shown = isinstance(light, BeamField) and not filling
        self.round_box.setVisible(shown)
        if not isinstance(light, BeamField) or not shown:
            return
        self.round_box.setToolTip("Width measured at right angles to the tilted beam")
        self.round_box.blockSignals(True)
        self.round_box.setChecked(light.round_across_beam)
        self.round_box.blockSignals(False)

    def show_stop(self, values: StopSetValues | None) -> None:
        """Show whether the fields can fill a stop and do, and, for the selected field, what
        the stop sets: those sliders are greyed out and show the calculated values.

        ``values`` is None when the stop sets nothing for the selected field (the setting is
        off, there is no stop, or the field cannot fill it). Cheap enough for every redraw.
        """
        self.show_profile()
        state = self.model.state
        has_stop = stop_index(state) is not None
        self.fill_stop_box.setEnabled(has_stop)
        if has_stop:
            tip = "Aim every field's rays so that they fill the aperture stop"
        else:
            tip = "Choose an aperture stop first: right-click a lens or aperture"
        self.fill_stop_box.setToolTip(tip)
        self.fill_stop_box.blockSignals(True)
        self.fill_stop_box.setChecked(state.fields_fill_stop)
        self.fill_stop_box.blockSignals(False)

        light = state.selected_field
        for control in controls_of(light):
            if control.attribute not in STOP_SET_ATTRIBUTES:
                continue
            slider = self.value_sliders[control.attribute]
            calculated = None if values is None else getattr(values, control.attribute)
            if calculated is not None:
                show_slider_value(slider, control, calculated)
                slider.setEnabled(False)
            elif not slider.isEnabled():
                show_slider_value(slider, control, getattr(light, control.attribute))
                slider.setEnabled(True)
        self.show_field_rows()
        self.field_sketch.update()

    def show_ray_count(self) -> None:
        """Show the design's ray count, or, while the window draws a set number of rays in its
        place ("Colour by height", #360), that number, greyed."""
        drawn = self.drawn_ray_count
        self.rays_box.blockSignals(True)
        self.rays_box.setValue(self.model.state.rays_per_field if drawn is None else drawn)
        self.rays_box.blockSignals(False)
        self.rays_box.setEnabled(drawn is None)
