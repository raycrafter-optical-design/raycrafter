"""The field editor: the panel for adding, removing and editing fields.

It takes the place of the bottom-right plots while the "Add field" tool is active, so the
user sees the effect of each change on the bench and the other plots.

A field is a beam of light entering the bench (``raycrafter.core.state.BeamField``), or a
point of a finite object on the source plane (``ObjectPoint``). Every field of a design is
of one kind, chosen by the "Light" switch, which is shown in the context bar
(``light_controls``); switching converts them all (``OpticalModel.set_finite_object``).

The list on the left shows every field with a swatch of its colour; "+" adds a field (a
copy of the selected one) and "-" removes the selected fields (one always remains). The form
on the right edits the field that is current in the list, which is also the field the
single-field analyses use. Below it is the one setting shared by all fields: how many rays
are drawn for each. Every change is applied to the model at once.
"""

from __future__ import annotations

import math

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QConicalGradient,
    QIcon,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
)
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QColorDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListView,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import field_name
from raycrafter.core.state import MAX_RAYS_PER_FIELD, MIN_RAYS_PER_FIELD, AnyField, ObjectPoint
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.style import CONTEXT_BAR_BOX_HEIGHT_PX
from raycrafter.gui.undo_keys import leave_undo_keys_to_window

SWATCH_SIZE_PX = 12  # the colour square beside each field in the list
LIST_WIDTH_PX = 110
SPIN_BOX_WIDTH_PX = 100  # every value box has this width, so the form lines up
STRIP_BUTTON_SIZE_PX = (18, 15)  # the small square "+" and "-" under the list

# Square-cornered buttons, joined to the list like the add/remove strip under a macOS list.
STRIP_BUTTON_STYLE = """
QPushButton {
    border: 1px solid palette(mid);
    border-radius: 0px;
    background: palette(button);
    padding: 0px;
}
QPushButton:pressed { background: palette(mid); }
QPushButton:disabled { color: palette(mid); }
"""

# The editable properties of each kind of field:
# (attribute, label, minimum, maximum, step, decimals).
WAVELENGTH_PROPERTY = ("wavelength_nm", "Wavelength (nm)", 300.0, 2000.0, 5.0, 0)
BEAM_PROPERTIES = [
    ("diameter_mm", "Width (mm)", 0.1, 60.0, 1.0, 1),
    ("angle_deg", "Angle (deg)", -20.0, 20.0, 0.1, 1),
    ("vergence_dioptres", "Vergence (D)", -10.0, 10.0, 0.05, 2),
    ("offset_mm", "Offset (mm)", -30.0, 30.0, 0.5, 1),
    WAVELENGTH_PROPERTY,
]
OBJECT_POINT_PROPERTIES = [
    ("height_y_mm", "Height y (mm)", -30.0, 30.0, 0.1, 2),
    ("height_x_mm", "Height x (mm)", -30.0, 30.0, 0.1, 2),
    ("numerical_aperture", "NA", 0.001, 0.95, 0.01, 3),
    WAVELENGTH_PROPERTY,
]
# Every property once, in the order of the form (the wavelength is shared).
ALL_PROPERTIES = BEAM_PROPERTIES[:-1] + OBJECT_POINT_PROPERTIES

# The "Light" switch: (text, True for a finite object) per item.
LIGHT_KINDS = [("Beams (object at infinity)", False), ("Object points (finite object)", True)]
LIGHT_BOX_WIDTH_PX = 210


def properties_of(light: AnyField) -> list[tuple]:
    """The editable properties of a field of this kind."""
    return OBJECT_POINT_PROPERTIES if isinstance(light, ObjectPoint) else BEAM_PROPERTIES


def reset_colour_icon(size_px: int = 64) -> QIcon:
    """A colour wheel with a circular "reset" arrow drawn over it."""
    pixmap = QPixmap(size_px, size_px)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    centre = QPointF(size_px / 2, size_px / 2)

    # The wheel: a full hue circle.
    wheel = QConicalGradient(centre, 0)
    for step in range(7):
        wheel.setColorAt(step / 6, QColor.fromHsv(int(step / 6 * 359) % 360, 255, 255))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(wheel))
    margin = size_px * 0.06
    painter.drawEllipse(QRectF(margin, margin, size_px - 2 * margin, size_px - 2 * margin))

    # The arrow: an open arc (gap at the top right) with a head, drawn dark on a white halo
    # so it shows against every hue.
    radius = size_px * 0.3
    arc_rect = QRectF(centre.x() - radius, centre.y() - radius, 2 * radius, 2 * radius)
    start_deg, span_deg = 60, 280  # Qt angles: counter-clockwise from 3 o'clock
    arc = QPainterPath()
    arc.arcMoveTo(arc_rect, start_deg)
    arc.arcTo(arc_rect, start_deg, span_deg)
    end_angle = math.radians(start_deg + span_deg)
    tip = QPointF(
        centre.x() + radius * math.cos(end_angle), centre.y() - radius * math.sin(end_angle)
    )
    # Direction of travel at the end of a counter-clockwise arc.
    direction = QPointF(-math.sin(end_angle), -math.cos(end_angle))
    normal = QPointF(-direction.y(), direction.x())
    head = size_px * 0.2
    head_polygon = QPolygonF(
        [
            QPointF(tip.x() + direction.x() * head * 0.6, tip.y() + direction.y() * head * 0.6),
            QPointF(tip.x() + normal.x() * head * 0.8, tip.y() + normal.y() * head * 0.8),
            QPointF(tip.x() - normal.x() * head * 0.8, tip.y() - normal.y() * head * 0.8),
        ]
    )
    for colour, width in ((QColor("white"), size_px * 0.17), (QColor("#222222"), size_px * 0.08)):
        painter.setPen(QPen(colour, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.setBrush(QBrush(colour))
        painter.strokePath(arc, painter.pen())
        painter.drawPolygon(head_polygon)
    painter.end()
    return QIcon(pixmap)


def colour_swatch(colour: str) -> QIcon:
    """A small filled square of the given colour, for the field list."""
    pixmap = QPixmap(SWATCH_SIZE_PX, SWATCH_SIZE_PX)
    pixmap.fill(QColor(colour))
    return QIcon(pixmap)


class FieldEditor(QWidget):
    """List of fields with "+" and "-", and a form for the current field.

    Parameters
    ----------
    model : OpticalModel
        The bench whose fields are edited.

    Attributes
    ----------
    light_controls : QWidget
        The "Light" switch, for the main window to put in the context bar.

    Signals
    -------
    fields_changed(object)
        A field was added, removed, edited or selected; the model is already updated. The
        argument is None, or for a value box a key naming the value changed, so that undo
        can treat a run of small steps as one.
    """

    fields_changed = pyqtSignal(object)

    def __init__(self, model: OpticalModel) -> None:
        super().__init__()
        self.model = model

        self.field_list = QListWidget()
        self.field_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.add_button = QPushButton("+")
        self.remove_button = QPushButton("−")  # a minus sign, the width of the "+"
        for button in (self.add_button, self.remove_button):
            button.setFixedSize(*STRIP_BUTTON_SIZE_PX)
            button.setStyleSheet(STRIP_BUTTON_STYLE)
        self.add_button.setToolTip("Add a field: a copy of the selected one")
        self.remove_button.setToolTip("Remove the selected fields")

        self.light_kind_box = CurrentFirstComboBox()
        # A plain list view instead of the native macOS popup. The native popup ignores the
        # style sheet (the highlighted item's text was unreadable) and moves the list so that
        # the current item sits over the box, so the items jumped about as one was picked.
        self.light_kind_box.setView(QListView())
        for text, finite_object in LIGHT_KINDS:
            self.light_kind_box.addItem(text, finite_object)
        self.light_kind_box.setFixedSize(LIGHT_BOX_WIDTH_PX, CONTEXT_BAR_BOX_HEIGHT_PX)
        self.light_kind_box.setToolTip(
            "Beams: light from an object at infinity, each field an angle and a width.\n"
            "Object points: a finite object on the source plane, each field a height and an NA."
        )
        self.light_controls = QWidget()
        light_row = QHBoxLayout(self.light_controls)
        light_row.setContentsMargins(0, 0, 0, 0)
        light_row.setSpacing(6)
        light_row.addWidget(QLabel("Light"))
        light_row.addWidget(self.light_kind_box)
        light_row.addStretch(1)

        self.value_boxes: dict[str, QDoubleSpinBox] = {}
        self.form = form = QFormLayout()
        for attribute, label, minimum, maximum, step, decimals in ALL_PROPERTIES:
            box = QDoubleSpinBox()
            box.setRange(minimum, maximum)
            box.setSingleStep(step)
            box.setDecimals(decimals)
            box.setFixedWidth(SPIN_BOX_WIDTH_PX)
            leave_undo_keys_to_window(box)
            # Bind the attribute name now; the lambda would otherwise see the loop's last one.
            box.valueChanged.connect(
                lambda value, attribute=attribute: self.set_field_value(attribute, value)
            )
            self.value_boxes[attribute] = box
            form.addRow(label, box)

        # The colour is a filled rectangle (click to change it), followed by a small square
        # button that goes back to the colour of the wavelength. Together they are as wide
        # as a spin box, so the form's right edge stays close to the boxes.
        self.colour_button = QPushButton()
        self.colour_button.setToolTip("Draw this field in a colour of your choice")
        self.auto_colour_button = QPushButton()
        self.auto_colour_button.setIcon(reset_colour_icon())
        self.auto_colour_button.setToolTip("Reset: draw this field in the colour of its wavelength")
        button_height_px = self.value_boxes["wavelength_nm"].sizeHint().height()
        self.auto_colour_button.setFixedSize(button_height_px, button_height_px)
        self.auto_colour_button.setIconSize(self.auto_colour_button.size() * 0.8)
        self.colour_button.setFixedHeight(button_height_px)
        colour_row = QHBoxLayout()
        colour_row.setContentsMargins(0, 0, 0, 0)
        colour_row.setSpacing(4)
        colour_row.addWidget(self.colour_button, 1)
        colour_row.addWidget(self.auto_colour_button)
        form.addRow("Colour", colour_row)

        self.rays_box = QSpinBox()
        self.rays_box.setRange(MIN_RAYS_PER_FIELD, MAX_RAYS_PER_FIELD)
        self.rays_box.setSingleStep(2)  # odd counts only
        # Wait for the whole number: typing "21" would otherwise apply "2" on the way.
        self.rays_box.setKeyboardTracking(False)
        self.rays_box.setFixedWidth(SPIN_BOX_WIDTH_PX)
        self.rays_box.setToolTip(
            "Rays drawn for each field, here and in the report (an odd number).\n"
            "The spot diagram and other analyses are not affected."
        )
        leave_undo_keys_to_window(self.rays_box)
        self.rays_box.valueChanged.connect(self.set_rays_per_field)
        form.addRow("Rays per field", self.rays_box)

        self._lay_out(form)
        self.add_button.clicked.connect(self.add_field)
        self.remove_button.clicked.connect(self.remove_selected_fields)
        self.field_list.currentRowChanged.connect(self.on_current_row_changed)
        self.field_list.itemSelectionChanged.connect(self.update_remove_button)
        self.colour_button.clicked.connect(self.choose_colour)
        self.auto_colour_button.clicked.connect(self.use_wavelength_colour)
        self.light_kind_box.currentIndexChanged.connect(self.on_light_kind_changed)
        self.refresh()

    def _lay_out(self, form: QFormLayout) -> None:
        """The list with its +/- strip directly below it on the left, the form on the right."""
        # No gaps: the buttons sit tight against the list's bottom edge and each other, and
        # a stretch keeps them at the left rather than spread across the column.
        plus_minus_row = QHBoxLayout()
        plus_minus_row.setSpacing(0)
        plus_minus_row.addWidget(self.add_button)
        plus_minus_row.addWidget(self.remove_button)
        plus_minus_row.addStretch(1)
        list_column = QVBoxLayout()
        list_column.setSpacing(0)
        list_column.addWidget(self.field_list)
        list_column.addLayout(plus_minus_row)

        form_column = QVBoxLayout()
        form_column.addLayout(form)
        form_column.addStretch(1)

        # The list is as tall as the panel; the form sits beside it, at the top.
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.field_list.setFixedWidth(LIST_WIDTH_PX)
        layout.addLayout(list_column)
        layout.addSpacing(12)
        layout.addLayout(form_column)
        layout.addStretch(1)

    # ------------------------------------------------------------------ showing the fields

    def refresh(self) -> None:
        """Rebuild the list from the model, select the model's selected field, fill the form."""
        fields = self.model.state.fields
        self.field_list.blockSignals(True)
        self.field_list.clear()
        for index, beam in enumerate(fields):
            item = QListWidgetItem(field_name(index))
            item.setIcon(colour_swatch(beam.display_colour()))
            self.field_list.addItem(item)
        self.field_list.setCurrentRow(self.model.state.selected_field_index)
        self.field_list.blockSignals(False)
        self.update_remove_button()
        self.fill_form(self.model.state.selected_field)
        self.rays_box.blockSignals(True)
        self.rays_box.setValue(self.model.state.rays_per_field)
        self.rays_box.blockSignals(False)

    def fill_form(self, light: AnyField) -> None:
        """Show a field's kind and values, without these updates counting as edits.

        Only the rows for the field's kind are shown. A field loaded from a file or set by a
        script may lie outside a box's usual range. Qt would silently clamp it, so the box
        would show a value the model does not have; instead the box's range is widened to
        include it.
        """
        self.light_kind_box.blockSignals(True)
        finite_object = isinstance(light, ObjectPoint)
        self.light_kind_box.setCurrentIndex(self.light_kind_box.findData(finite_object))
        self.light_kind_box.blockSignals(False)
        shown = properties_of(light)
        shown_attributes = {attribute for attribute, *_rest in shown}
        for attribute, box in self.value_boxes.items():
            self.form.setRowVisible(box, attribute in shown_attributes)
        for attribute, _label, minimum, maximum, _step, _decimals in shown:
            box = self.value_boxes[attribute]
            value = getattr(light, attribute)
            box.blockSignals(True)
            box.setRange(min(minimum, value), max(maximum, value))
            box.setValue(value)
            box.blockSignals(False)
        self._show_colour(light)

    def _show_colour(self, beam: AnyField) -> None:
        """Fill the colour rectangle with the field's colour; enable reset if it is its own."""
        self.colour_button.setStyleSheet(
            f"QPushButton {{ background-color: {beam.display_colour()}; "
            "border: 1px solid palette(mid); border-radius: 0px; }"
        )
        self.auto_colour_button.setEnabled(beam.colour is not None)

    def update_remove_button(self) -> None:
        """ "-" works only when something is selected and at least one field would remain."""
        selected_count = len(self.field_list.selectedIndexes())
        field_count = len(self.model.state.fields)
        self.remove_button.setEnabled(0 < selected_count < field_count)

    def _update_current_swatch(self) -> None:
        """Recolour the current field's swatch (after a colour or wavelength change)."""
        item = self.field_list.item(self.model.state.selected_field_index)
        if item is not None:
            item.setIcon(colour_swatch(self.model.state.selected_field.display_colour()))

    # ------------------------------------------------------------------ user actions

    def on_current_row_changed(self, row: int) -> None:
        """Another field was picked in the list: it becomes the selected field."""
        if row < 0:
            return
        self.model.select_field(row)
        self.fill_form(self.model.state.selected_field)
        self.fields_changed.emit(None)

    def on_light_kind_changed(self, _index: int) -> None:
        """The "Light" switch changed: make every field a beam or an object point."""
        self.model.set_finite_object(bool(self.light_kind_box.currentData()))
        self.refresh()
        self.fields_changed.emit(None)

    def add_field(self) -> None:
        """Add a copy of the selected field and select it."""
        self.model.add_field()
        self.refresh()
        self.fields_changed.emit(None)

    def remove_selected_fields(self) -> None:
        """Remove every field selected in the list (one always remains)."""
        rows = [index.row() for index in self.field_list.selectedIndexes()]
        self.model.remove_fields(rows)
        self.refresh()
        self.fields_changed.emit(None)

    def set_field_value(self, attribute: str, value: float) -> None:
        """A value box changed: apply it to the selected field straight away."""
        setattr(self.model.state.selected_field, attribute, float(value))
        if attribute == "wavelength_nm":
            self._update_current_swatch()
            self._show_colour(self.model.state.selected_field)
        self.fields_changed.emit(("field", self.model.state.selected_field_index, attribute))

    def set_rays_per_field(self, ray_count: int) -> None:
        """The ray count changed: apply it. An even number typed becomes the next odd one."""
        if ray_count % 2 == 0:
            self.rays_box.setValue(ray_count + 1)  # calls this again; the maximum is odd
            return
        self.model.set_rays_per_field(ray_count)
        self.fields_changed.emit(("rays per field",))

    def choose_colour(self) -> None:
        """Let the user pick the selected field's colour."""
        beam = self.model.state.selected_field
        colour = QColorDialog.getColor(QColor(beam.display_colour()), self, "Field colour")
        if colour.isValid():
            self.set_colour(colour.name())

    def use_wavelength_colour(self) -> None:
        """Go back to drawing the selected field in the colour of its wavelength."""
        self.set_colour(None)

    def set_colour(self, colour: str | None) -> None:
        """Set the selected field's own colour (None for the colour of its wavelength)."""
        self.model.state.selected_field.colour = colour
        self._show_colour(self.model.state.selected_field)
        self._update_current_swatch()
        self.fields_changed.emit(None)
