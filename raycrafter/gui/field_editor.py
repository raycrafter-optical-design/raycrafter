"""The field editor: the panel for adding, removing and editing fields.

It takes the place of the bottom-right plots while the "Add field" tool is active, so the
user sees the effect of each change on the bench and the other plots.

A field is a beam of light entering the bench (``raycrafter.core.state.BeamField``), or a
point of a finite object on the source plane (``ObjectPoint``). Every field of a design is
of one kind, chosen by the "Light" switch at the top; switching converts them all
(``OpticalModel.set_finite_object``).

The switch has a third entry, "Tissue phantom": a scattering tissue under the design is then the
source of the light the tissue-phantom analyses follow (``raycrafter.gui.phantom_editor``). Its
controls take the place of everything below the switch (the fields' values, the list and the
settings), and the fields are object points, which that light needs. Choosing beams or object
points takes the phantom away again.

"Light guide" puts the end of a fibre on the source plane (``raycrafter.core.light_guide``,
#330): its core diameter and NA replace the points' heights and NA, and the profile drop-down
beside the switch weighs its cones. The list shows wavelengths, edited by "+", "-" and "λ".
The fibre and its cone sit below the colour and ray controls on the right. Choosing
anything else takes it away and puts back the fields it stood in for.

Below the Light switch is the field table, with a swatch of each field's colour ("+" adds
a copy of the selected field and "-" removes the selected ones; one always remains).
Its values (wavelength, width, angle and vergence; or heights and NA) are typed in the table
(``field_table``). Below it, a beam's offsets, then the beam profile, colouring, ray count and
the stop box, beside the end view (``field_sketch``). The field that is
current in the list is also the one the single-field analyses use.

With scanning mirrors on the bench (#487) the light is beams only: the other kinds in the "Light"
switch are greyed out, and the beam's angle and offsets, which the scanners set, cannot be
edited (their boxes stay, greyed, so that nothing moves).

For a beam, the "Round across the beam" box (``BeamField.round_across_beam``) measures its
width across the beam itself. Its row is taken by "Fill ... % of the stop"
(``OpticalState.stop_fill_fraction``) while the fields fill the stop.

"Colour by" chooses how the whole design is coloured (``raycrafter.core.field_colours``):
"Automatic" lets the rule follow the fields, and says which rule it has in force.
The hue strip and the colour-wheel button give the current field a colour of the user's
own, which switches to "My choice".

Every change is applied to the model at once. While a slider, sketch handle or the hue strip is held,
``is_dragging`` is True, so that the window leaves the slower work until it is released.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import (
    QColor,
)
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QColorDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QMenu,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from raycrafter.core.beam_profile import FILL_FACTOR_RANGE, is_gaussian
from raycrafter.core.field_colours import (
    field_colours,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import (
    MAX_RAYS_PER_FIELD,
    MIN_RAYS_PER_FIELD,
    BeamProfile,
    LightGuide,
)
from raycrafter.core.stop import STOP_FILL_RANGE
from raycrafter.gui.bar_controls import SLIM_PROPERTY
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.fibre_sketch import FibreSketch
from raycrafter.gui.field_controls import (
    COLOUR_RULE_BOX_WIDTH_PX,
    COMBO_HEIGHT_PX,
    FIBRE_DRAWING_HEIGHT_PX,
    FIBRE_DRAWING_MARGINS_PX,
    FILL_BOX_WIDTH_PX,
    GUIDE_LIGHT,
    GUIDE_PREFIX,
    GUIDE_RAYS,
    GUIDE_RAYS_TIP,
    LIGHT_BOX_WIDTH_PX,
    LIGHT_KINDS,
    OBJECT_ROW_SPACING_PX,
    PAIR_GAP_PX,
    PAIRED_ROW_LABELS,
    PAIRED_ROWS,
    PHANTOM_LIGHT,
    POLARISATION_BOX_WIDTH_PX,
    PROFILE_BOX_WIDTH_PX,
    PROFILES,
    RAYS_BOX_WIDTH_PX,
    ROW_SPACING_PX,
    SPIN_BOX_HEIGHT_PX,
    STRIP_BUTTON_SIZE_PX,
    STRIP_BUTTON_STYLE,
    STYLED_BOX_EXTRA_PX,
    VALUE_CONTROLS,
    VIGNETTING_TIP,
    WAVELENGTH_CONTROL,
    WHEEL_BUTTON_SIZE_PX,
    colour_wheel_icon,
)
from raycrafter.gui.field_editor_display import FieldEditorDisplay
from raycrafter.gui.field_sketch import FieldSketch
from raycrafter.gui.field_table import (
    BEAM_HEADINGS,
    COLUMN_EDGES,
    TABLE_ROWS,
    FieldTable,
)
from raycrafter.gui.hue_strip import HueStrip
from raycrafter.gui.phantom_editor import PhantomEditor
from raycrafter.gui.scaled_slider import ScaledSlider
from raycrafter.gui.source_polarisation_row import SourcePolarisationRow
from raycrafter.gui.source_power_row import SourcePowerRow
from raycrafter.gui.style import check_box, section_label
from raycrafter.gui.undo_keys import leave_undo_keys_to_window


def _size_box(box: QSpinBox | QDoubleSpinBox) -> None:
    """Give a number box its height (``SPIN_BOX_HEIGHT_PX``), with its text in the middle of it
    from top to bottom; its horizontal alignment is kept. The box is drawn by the style sheet
    (``sized`` in ``gui.style``), as macOS's own is cut off at this height, and laid out by its
    own outline, without the room macOS keeps round its native boxes."""
    box.setProperty("sized", True)
    box.setAttribute(Qt.WidgetAttribute.WA_LayoutUsesWidgetRect)
    box.setFixedHeight(SPIN_BOX_HEIGHT_PX)
    box.setAlignment(box.alignment() | Qt.AlignmentFlag.AlignVCenter)


def _size_drop_down(box: CurrentFirstComboBox) -> None:
    """Give a drop-down the height and slim padding of the context bar's."""
    box.setProperty(SLIM_PROPERTY, True)
    box.setFixedHeight(COMBO_HEIGHT_PX)


def _size_slider(slider: ScaledSlider) -> None:
    """Size a slider's box (``_size_box``), and lay its track out by its own outline too, so
    that its row is as tall as the box: macOS keeps room round a native slider."""
    _size_box(slider.box)
    slider.slider.setAttribute(Qt.WidgetAttribute.WA_LayoutUsesWidgetRect)


def _keep_room(widget: QWidget) -> None:
    """Keep the widget's room in its layout while it is hidden, so that showing and hiding it
    moves and resizes nothing else (CLAUDE.md, "GUI conventions")."""
    policy = widget.sizePolicy()
    policy.setRetainSizeWhenHidden(True)
    widget.setSizePolicy(policy)


def _keep_wide_enough(box: CurrentFirstComboBox, least_width_px: int) -> None:
    """Give a drop-down a width that does not stretch, but that its text always fits in:
    fonts are wider on some systems (Linux).

    The minimum is the larger of the least width and the size hint: with only the first, the
    layout may squeeze a Fixed box below its size hint and clip its text.
    """
    box.setMinimumWidth(max(least_width_px, box.sizeHint().width()))
    box.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)


class FieldEditor(FieldEditorDisplay, QWidget):
    """The current field's values, the list of fields, and the colour and ray settings.

    Its methods are in two files: this one (building the controls and turning edits into
    calls on the model) and ``field_editor_display.FieldEditorDisplay`` (filling the controls
    from the design).

    Parameters
    ----------
    model : OpticalModel
        The bench whose fields are edited.

    Signals
    -------
    fields_changed(object)
        A field was added, removed, edited or selected; the model is already updated. The
        argument is None, or for a value a key naming the value changed, so that undo can
        treat a run of small steps as one.
    drag_finished
        A slider or the hue strip was released.
    refused(str)
        A change was refused; the argument says why, in words for the user.
    light_shown
        The "Light" switch was shown on the design's kind of light (``show_light_kind``).
    """

    fields_changed = pyqtSignal(object)
    drag_finished = pyqtSignal()
    refused = pyqtSignal(str)
    light_shown = pyqtSignal()

    def __init__(self, model: OpticalModel) -> None:
        super().__init__()
        self.model = model
        self.phantom_editor = PhantomEditor(model)  # the window connects its signals
        # The light guide and its profile last switched off, put back when chosen again
        self.guide_set_aside: tuple[LightGuide, BeamProfile] | None = None
        self._scan_locked: set[str] = set()  # the boxes greyed out because scanners set them
        # Rays drawn per field in place of the design's count ("Colour by height", #360)
        self.drawn_ray_count: int | None = None

        layout = QVBoxLayout(self)
        self.setObjectName("fieldEditor")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(4)
        self._build_values()
        layout.addWidget(self.light_header)
        self.list_panel = QWidget()
        list_layout = QVBoxLayout(self.list_panel)
        list_layout.setContentsMargins(0, 0, 0, 0)
        list_layout.setSpacing(0)
        list_layout.addLayout(self._build_field_list())
        # Its own height: room to spare would otherwise open a gap under the column headings.
        self.list_panel.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        layout.addWidget(self.list_panel)
        layout.addWidget(self.values_stack, stretch=1)
        self.settings_layout = self._build_settings()
        self.settings_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.settings_panel = QWidget()
        self.settings_panel.setLayout(self.settings_layout)
        self.settings_layout.setContentsMargins(0, 0, 0, 0)
        self.settings_panel.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self.settings_profile_slot = QVBoxLayout()
        self.settings_layout.insertLayout(0, self.settings_profile_slot)
        self.settings_profile_slot.addWidget(self.profile_row)
        self.settings_profile_slot.addWidget(self.polarisation_row)
        self.settings_profile_slot.addWidget(self.power_row)
        # Every kind of light has one layout (#454): the table (or a guide's wavelengths) on
        # top, then its values and settings in a column beside its drawing.
        self.values_settings_slot.addWidget(self.settings_panel)
        # A guide's fibre goes under its core and NA, which it draws, before the settings.
        self.fibre_drawing = QWidget()
        drawing_layout = QVBoxLayout(self.fibre_drawing)
        drawing_layout.setContentsMargins(*FIBRE_DRAWING_MARGINS_PX)
        drawing_layout.addWidget(self.fibre_sketch)
        self.fibre_sketch.setFixedHeight(FIBRE_DRAWING_HEIGHT_PX)
        left_layout = self.left_column.layout()
        left_layout.insertWidget(left_layout.indexOf(self.form_panel) + 1, self.fibre_drawing)
        self.editor_layout = layout
        self.refresh()
        # The initial form is assembled before its mode-specific rows and sliders are hidden.
        # Refresh the nested minimum sizes before the window measures the editor.
        for nested in (self.form, self.settings_layout, self.left_column.layout()):
            nested.invalidate()
        self.form_panel.updateGeometry()
        self.left_column.updateGeometry()
        self.fields_row.invalidate()
        self.values_page.layout().invalidate()
        self.values_page.updateGeometry()
        self.values_stack.updateGeometry()
        self.editor_layout.invalidate()

    def minimum_width_for_modes(self) -> int:
        """The least width at which every kind of light fits."""
        return self.minimumSizeHint().width()

    def fit_list_height(self) -> None:
        """Give the list room for five rows, empty or not, so that nothing below it moves as
        fields are added; more rows scroll."""
        row = max(21, self.field_list.fontMetrics().height() + 4)
        self.list_stack.setFixedHeight(TABLE_ROWS * row + 2)

    def _edit_from_sketch(self, attribute: str, value: float) -> None:
        """Use the existing number box's range, precision and model setter."""
        box = self.value_boxes[attribute]
        if box.isEnabled():
            box.setValue(value)

    def _arrange(self) -> None:
        """Show what the light has: its drawing (the end view, or a light guide's fibre), the
        beam profile, and the stop box, which a light guide has not."""
        state = self.model.state
        guide = state.light_guide is not None
        phantom = state.tissue_phantom is not None
        self.fibre_drawing.setVisible(guide)
        self.sketch_panel.setVisible(not phantom and not guide)
        spacing = OBJECT_ROW_SPACING_PX if state.has_finite_object else ROW_SPACING_PX
        self.settings_grid.setVerticalSpacing(spacing)
        self.profile_row.setVisible(guide or not state.has_finite_object)
        self.fill_stop_box.setVisible(not guide)
        self.set_values_height()

    # ------------------------------------------------------------------ building

    def _build_values(self) -> None:
        """Build the Light switch, the values and source sketch, and the phantom page."""
        self.light_kind_box = CurrentFirstComboBox()
        for text, finite_object in LIGHT_KINDS:
            self.light_kind_box.addItem(text, finite_object)
        _size_drop_down(self.light_kind_box)
        _keep_wide_enough(self.light_kind_box, LIGHT_BOX_WIDTH_PX)
        self.light_kind_box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.light_kind_box.setToolTip("Kind of light")
        self.light_kind_box.currentIndexChanged.connect(self.on_light_kind_changed)

        self.form = QFormLayout()
        self.form.setContentsMargins(0, 0, 0, 0)
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.form.setVerticalSpacing(ROW_SPACING_PX)
        self.profile_box = CurrentFirstComboBox()
        for text, profile in PROFILES:
            self.profile_box.addItem(text, profile)
        _size_drop_down(self.profile_box)
        _keep_wide_enough(self.profile_box, PROFILE_BOX_WIDTH_PX)
        self.profile_box.setToolTip(
            "The beam profile. Gaussian: cut off at an edge (the beam's width, the stop it\n"
            "fills), as the fill factor beside it says."
        )
        self.profile_box.currentIndexChanged.connect(self.on_profile_changed)
        # What a light guide draws: cones from points, or beams across the core
        self.guide_rays_box = CurrentFirstComboBox()
        for text, rays in GUIDE_RAYS:
            self.guide_rays_box.addItem(text, rays)
        _size_drop_down(self.guide_rays_box)
        self.guide_rays_box.setToolTip(GUIDE_RAYS_TIP)
        self.guide_rays_box.currentIndexChanged.connect(self.on_guide_rays_changed)
        self.fill_group = self._build_fill_group()
        # Both come and go (object points have no profile, only a Gaussian has a fill factor):
        # their room stays, so that nothing else moves or changes size as they do.
        _keep_room(self.profile_box)
        _keep_room(self.fill_group)
        # One row across both columns of the form: beside the long labels of the other rows,
        # the two drop-downs would have no room for their text.
        self.light_header = QWidget()
        light_row = QHBoxLayout(self.light_header)
        self.light_row = light_row
        # Room under the Light drop-down, so that the table does not crowd it.
        light_row.setContentsMargins(0, 0, 0, 5)
        light_row.setSpacing(8)
        light_row.addWidget(section_label("Light"))
        light_row.addWidget(self.light_kind_box, 1)
        profile_row = QHBoxLayout()
        profile_row.setContentsMargins(0, 0, 0, 0)
        profile_row.setSpacing(10)  # profile, then (a guide's) rays, then the fill: apart
        profile_row.addWidget(self.profile_box)
        profile_row.addWidget(self.guide_rays_box)
        profile_row.addWidget(self.fill_group)
        profile_row.addStretch(1)
        self.value_sliders: dict[str, ScaledSlider] = {}
        self.paired_rows: dict[str, QWidget] = {}
        self.paired_slots: dict[str, QHBoxLayout] = {}
        for control in VALUE_CONTROLS:
            slider = control.make_slider()
            # Bind the attribute name now; the lambda would otherwise see the loop's last one.
            setter = (
                self.set_guide_value
                if control.attribute.startswith(GUIDE_PREFIX)
                else self.set_field_value
            )
            slider.value_changed.connect(
                lambda value, attribute=control.attribute, setter=setter: setter(attribute, value)
            )
            slider.drag_finished.connect(self.drag_finished.emit)
            _size_slider(slider)
            self.value_sliders[control.attribute] = slider
            if control.attribute in PAIRED_ROWS:
                self._add_to_paired_row(control.attribute, slider)
            else:
                self.form.addRow(control.label, slider)
            # Number boxes only: the context bar has the sliders.
            slider.slider.setVisible(False)
            slider.box.setToolTip(
                {"offset_mm": "Offset in y", "offset_x_mm": "Offset in x"}.get(
                    control.attribute, control.label
                )
            )
        self.value_boxes = {name: slider.box for name, slider in self.value_sliders.items()}
        # Tilt in x, which a ZMX import's galvo beams have: shown, not edited here.
        self.tilt_x_label = QLabel()
        self.tilt_x_label.setToolTip("Beam angle in x, out of the side view")
        self.form.addRow(self.tilt_x_label)
        # Zemax's vignetting factors, which a ZMX import's beams may have: shown, not edited.
        self.vignetting_label = QLabel()
        self.vignetting_label.setWordWrap(True)
        self.vignetting_label.setToolTip(VIGNETTING_TIP)
        self.form.addRow(self.vignetting_label)
        # These are in the settings, under the checkboxes: "Round across the beam" and
        # "Fill ... % of the stop".
        self.round_box = check_box("Round across the beam")
        self.round_box.toggled.connect(self.set_round_across_beam)
        # Laid out by its own outline, as the number boxes are: macOS's room round a native
        # checkbox would push the box out of the bottom of its row.
        self.round_box.setAttribute(Qt.WidgetAttribute.WA_LayoutUsesWidgetRect)
        self.fill_fraction_row = self._build_fill_fraction_row()

        values_page = QWidget()
        page_layout = QVBoxLayout(values_page)
        page_layout.setContentsMargins(0, 6, 0, 0)  # room under the table's rule
        self.profile_row = QWidget()  # put among the settings by __init__
        self.profile_row.setLayout(profile_row)
        self.polarisation_row = SourcePolarisationRow()  # there too (#592)
        _size_drop_down(self.polarisation_row.kind_box)
        _size_box(self.polarisation_row.angle_box)
        _keep_wide_enough(self.polarisation_row.kind_box, POLARISATION_BOX_WIDTH_PX)
        self.polarisation_row.changed.connect(self.on_polarisation_changed)
        self.power_row = SourcePowerRow()
        _size_box(self.power_row.power_box)
        self.power_row.changed.connect(self.on_power_changed)
        self.form_panel = QWidget()
        self.form_panel.setLayout(self.form)
        self.sketch_panel = QWidget()
        sketch_layout = QVBoxLayout(self.sketch_panel)
        self.sketch_layout = sketch_layout
        sketch_layout.setContentsMargins(0, 0, 0, 0)
        sketch_layout.setSpacing(2)
        # The end view only (#454): the side view's handles, which set several values at
        # once, were hard to read; every value it set has its own box.
        self.field_sketch = FieldSketch(
            lambda name: self.value_sliders[name].value(),
            lambda name: self.value_sliders[name].isEnabled(),
        )
        self.field_sketch.changed.connect(self._edit_from_sketch)
        self.field_sketch.drag_finished.connect(self.drag_finished.emit)
        sketch_layout.addWidget(self.field_sketch, 1)
        fields_row = QHBoxLayout()
        self.fields_row = fields_row
        fields_row.setContentsMargins(0, 0, 0, 0)
        fields_row.setSpacing(8)
        # The values, then the ray settings (put here by ``_arrange``), beside the end view.
        self.left_column = QWidget()
        left_layout = QVBoxLayout(self.left_column)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(ROW_SPACING_PX)
        left_layout.addWidget(self.form_panel)
        self.values_settings_slot = QVBoxLayout()
        left_layout.addLayout(self.values_settings_slot)
        left_layout.addStretch(1)
        fields_row.addWidget(self.left_column)
        fields_row.addWidget(self.sketch_panel, 1)
        page_layout.addLayout(fields_row, 1)
        # Its height does not count towards the stack's least: the fields' values, which show
        # far more often, would then be squeezed by room the phantom's page needs.
        self.phantom_editor.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Ignored)
        self.values_stack = QStackedWidget()
        self.values_stack.addWidget(values_page)
        self.values_stack.addWidget(self.phantom_editor)
        self.values_page = values_page

    def _build_fill_fraction_row(self) -> QWidget:
        """ "Fill [ 100 ] % of the stop", for while the fields fill the stop. It is in the
        settings, under the "Fields fill the stop" box."""
        self.fill_fraction_box = QSpinBox()
        low, high = STOP_FILL_RANGE
        self.fill_fraction_box.setRange(round(low * 100), round(high * 100))
        self.fill_fraction_box.setSingleStep(5)
        self.fill_fraction_box.setSuffix(" %")
        _size_box(self.fill_fraction_box)
        self.fill_fraction_box.setKeyboardTracking(False)  # wait for the whole number
        self.fill_fraction_box.setToolTip(
            "How much of the stop's radius the rays fill: less than 100 % underfills it, as a\n"
            "smaller pupil does. The beams' widths and NAs shrink with it, and the f-number grows."
        )
        leave_undo_keys_to_window(self.fill_fraction_box)
        self.fill_fraction_box.valueChanged.connect(self.set_stop_fill_fraction)
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Fill"))
        layout.addWidget(self.fill_fraction_box)
        layout.addWidget(QLabel("of the stop"))
        layout.addStretch(1)
        return row

    def _add_to_paired_row(self, attribute: str, slider: ScaledSlider) -> None:
        """Put a value's box on the row it shares with another (``PAIRED_ROWS``), each box
        just after its own label, with a wider gap before the next pair."""
        row_name, _text = PAIRED_ROWS[attribute]
        if row_name not in self.paired_rows:
            row_widget = QWidget()
            row = QHBoxLayout(row_widget)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(4)
            for position, (name, (other_row, text)) in enumerate(
                (name, entry) for name, entry in PAIRED_ROWS.items() if entry[0] == row_name
            ):
                if position:
                    row.addSpacing(PAIR_GAP_PX)
                row.addWidget(QLabel(text))
                self.paired_slots[name] = QHBoxLayout()
                row.addLayout(self.paired_slots[name])
            row.addStretch(1)
            self.paired_rows[row_name] = row_widget
            form_label = PAIRED_ROW_LABELS[row_name]
            if form_label:
                self.form.addRow(form_label, row_widget)
            else:
                self.form.addRow(row_widget)
        self.paired_slots[attribute].addWidget(slider)

    def _build_fill_group(self) -> QWidget:
        """The fill factor of a Gaussian beam, a label and its box, shown and hidden together."""
        self.fill_box = QDoubleSpinBox()
        self.fill_box.setDecimals(2)
        self.fill_box.setRange(*FILL_FACTOR_RANGE)
        self.fill_box.setSingleStep(0.1)
        self.fill_box.setSuffix("×")
        _size_box(self.fill_box)
        self.fill_box.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.fill_box.setKeyboardTracking(False)  # wait for the whole number
        # Wider if the font needs it (its widest text, the arrows and the border), and never
        # squeezed by the layout. Not the size hint: for a styled box Qt counts the arrows twice.
        widest_px = self.fill_box.fontMetrics().horizontalAdvance("10.00×")
        self.fill_box.setFixedWidth(max(FILL_BOX_WIDTH_PX, widest_px + STYLED_BOX_EXTRA_PX))
        leave_undo_keys_to_window(self.fill_box)
        self.fill_box.valueChanged.connect(self.on_fill_factor_changed)
        group = QWidget()
        group.setToolTip(
            "Fill factor: the Gaussian's 1/e² diameter over the edge that cuts it.\n"
            "1: cut at the 1/e² radius, 86.5% of the light through. Above 1 the edge is\n"
            "overfilled (the light across it more even, more of it lost); below 1, underfilled."
        )
        row = QHBoxLayout(group)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(3)
        row.addWidget(QLabel("fill ="))
        row.addWidget(self.fill_box)
        group.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        return group

    def _build_field_list(self) -> QVBoxLayout:
        """The list of fields with its "+" and "-" directly below it."""
        self.field_list = FieldTable(self.model, lambda attribute: self.value_boxes[attribute])
        self.field_list.setObjectName("fieldTable")
        self.field_list.value_edited.connect(self.set_table_value)
        self.add_button = QPushButton("+")
        self.remove_button = QPushButton("−")  # a minus sign, the width of the "+"
        for button in (self.add_button, self.remove_button):
            button.setFixedSize(*STRIP_BUTTON_SIZE_PX)
            button.setStyleSheet(STRIP_BUTTON_STYLE)
        self.add_button.setToolTip("Add a field: a copy of the selected one")
        self.remove_button.setToolTip("Remove the selected fields")
        self.wavelengths_button = QPushButton("λ")
        self.wavelengths_button.setFixedSize(*STRIP_BUTTON_SIZE_PX)
        self.wavelengths_button.setStyleSheet(STRIP_BUTTON_STYLE)
        self.wavelengths_button.setToolTip("Choose wavelengths")
        self.wavelengths_button.clicked.connect(self.ask_for_wavelengths)
        self.add_button.clicked.connect(self.add_field)
        self.remove_button.clicked.connect(self.remove_selected_fields)
        self.field_list.currentRowChanged.connect(self.on_current_row_changed)
        self.field_list.itemSelectionChanged.connect(self.update_remove_button)

        # No gaps: the buttons sit tight against the list's bottom edge and each other, and
        # a stretch keeps them at the left rather than spread across the column.
        self.field_actions = QWidget()
        plus_minus_row = QHBoxLayout(self.field_actions)
        plus_minus_row.setContentsMargins(0, 0, 0, 0)
        plus_minus_row.setSpacing(0)
        plus_minus_row.addWidget(self.add_button)
        plus_minus_row.addWidget(self.remove_button)
        plus_minus_row.addWidget(self.wavelengths_button)
        # A light guide is not a list of fields (Rob, 261209): its wavelengths take the list's
        # place; "+" and "-" add and remove them, and "λ" sets them all.
        self.guide_wavelength_list = QListWidget()
        self.guide_wavelength_list.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.guide_wavelength_list.setToolTip("The light guide's wavelengths")
        self.guide_wavelength_list.setObjectName("fieldTable")  # drawn as the field table
        self.guide_wavelength_list.itemSelectionChanged.connect(self.update_remove_button)
        self.list_stack = QStackedWidget()

        self.list_stack.addWidget(self.field_list)
        self.list_stack.addWidget(self.guide_wavelength_list)
        column = QVBoxLayout()
        column.setSpacing(0)
        self.table_headings = QWidget()
        self.table_headings.setObjectName("fieldTableHeadings")
        self.table_headings.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        headers = QHBoxLayout(self.table_headings)
        headers.setContentsMargins(4, 0, 4, 0)
        headers.setSpacing(0)
        self.column_labels = [QLabel(text) for text in BEAM_HEADINGS]
        weights = [round(100 * (end - start)) for start, end in pairwise(COLUMN_EDGES)]
        for label, weight in zip(self.column_labels, weights, strict=True):
            headers.addWidget(label, weight)
        column.addWidget(self.table_headings)
        column.addWidget(self.list_stack)
        column.addWidget(self.field_actions, alignment=Qt.AlignmentFlag.AlignLeft)
        self.list_column = column
        self.fit_list_height()
        return column

    def _build_settings(self) -> QVBoxLayout:
        """ "Colour by", the hue strip with the colour-wheel button, and the rays per field."""
        self.colour_rule_box = CurrentFirstComboBox()
        _size_drop_down(self.colour_rule_box)
        # Room over "Automatic (by wavelength)" for Linux's wider serif.
        # As wide as its longest choice, no wider.
        _keep_wide_enough(self.colour_rule_box, COLOUR_RULE_BOX_WIDTH_PX)
        self.colour_rule_box.setToolTip("How all the fields are coloured")
        self.colour_rule_box.currentIndexChanged.connect(self.on_colour_rule_changed)

        self.hue_strip = HueStrip()
        self.hue_strip.setToolTip(
            "Pick the colour the current field is drawn in (it does not change the wavelength)"
        )
        self.hue_strip.colour_picked.connect(self.set_colour)
        self.hue_strip.drag_finished.connect(self.drag_finished.emit)
        self.wheel_button = QPushButton()
        self.wheel_button.setObjectName("colourButton")
        self.wheel_button.setIcon(colour_wheel_icon())
        self.wheel_button.setFixedSize(WHEEL_BUTTON_SIZE_PX, WHEEL_BUTTON_SIZE_PX)
        self.wheel_button.setIconSize(self.wheel_button.size() * 0.8)
        self.wheel_button.setToolTip("Choose field colour")
        self.wheel_button.clicked.connect(self.choose_colour)
        self.colour_menu = QMenu(self.wheel_button)
        hue_action = QWidgetAction(self.colour_menu)
        self.hue_strip.setMinimumWidth(180)
        hue_action.setDefaultWidget(self.hue_strip)
        self.colour_menu.addAction(hue_action)
        self.colour_menu.addAction("More colours…", self.choose_colour)
        self.wheel_button.setMenu(self.colour_menu)

        self.rays_box = QSpinBox()
        self.rays_box.setRange(MIN_RAYS_PER_FIELD, MAX_RAYS_PER_FIELD)
        self.rays_box.setSingleStep(2)  # odd counts only
        # Wait for the whole number: typing "21" would otherwise apply "2" on the way.
        self.rays_box.setKeyboardTracking(False)
        self.rays_box.setFixedWidth(RAYS_BOX_WIDTH_PX)
        _size_box(self.rays_box)
        self.rays_box.setToolTip(
            "Rays drawn for each field, here and in the report (an odd number).\n"
            "The spot diagram and other analyses are not affected."
        )
        leave_undo_keys_to_window(self.rays_box)
        self.rays_box.valueChanged.connect(self.set_rays_per_field)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setVerticalSpacing(ROW_SPACING_PX)
        grid.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.settings_grid = grid
        grid.setColumnStretch(1, 1)
        left = Qt.AlignmentFlag.AlignLeft
        # Across both columns: "Automatic (by wavelength)" is wider than the second column.
        colour_row = QHBoxLayout()
        colour_row.setSpacing(6)
        colour_row.addWidget(QLabel("Colour by"))
        colour_row.addWidget(self.colour_rule_box)
        colour_row.addWidget(self.wheel_button)
        colour_row.addStretch(1)
        grid.addLayout(colour_row, 0, 0, 1, 3)
        grid.addWidget(QLabel("Rays per field"), 2, 0)
        grid.addWidget(self.rays_box, 2, 1, left)
        self.fill_stop_box = check_box("Fields fill the stop")
        self.fill_stop_box.toggled.connect(self.set_fields_fill_stop)
        # Laid out by its own outline, like "Round across the beam", so that the two line up
        # with each other and with the labels above them.
        self.fill_stop_box.setAttribute(Qt.WidgetAttribute.WA_LayoutUsesWidgetRect)
        for setting_box in (self.fill_stop_box, self.round_box):
            setting_box.setObjectName("settingCheck")  # room above it, in style.py
        grid.addWidget(self.fill_stop_box, 3, 0, 1, 3, left)
        grid.addWidget(self.round_box, 5, 0, 1, 3, left)
        grid.addWidget(self.fill_fraction_row, 6, 0, 1, 3)
        self.fibre_sketch = FibreSketch()

        column = QVBoxLayout()
        column.addLayout(grid)
        return column

    # ------------------------------------------------------------------ user actions

    def on_profile_changed(self, _index: int) -> None:
        """Another beam profile was chosen."""
        self.model.set_beam_profile(self.profile_box.currentData())
        self.fill_group.setVisible(is_gaussian(self.model.state))
        self.fields_changed.emit(None)

    def on_fill_factor_changed(self, value: float) -> None:
        """Another fill factor was typed or stepped to."""
        self.model.set_gaussian_fill_factor(value)
        self.fields_changed.emit(None)

    def on_polarisation_changed(self, kind: str, angle_deg: float | None) -> None:
        """Another polarisation of the light was chosen, or another angle of linear light."""
        self.model.set_source_polarisation(kind, angle_deg)
        self.show_profile()
        self.fields_changed.emit(("source polarisation", kind))

    def on_power_changed(self, power_mw: float | None) -> None:
        """The power of each beam was given, changed or taken away."""
        self.model.set_source_power(power_mw)
        self.fields_changed.emit(("source power",))

    def set_stop_fill_fraction(self, percent: int) -> None:
        """The "Fill ... % of the stop" box was changed."""
        self.model.set_stop_fill_fraction(percent / 100.0)
        self.fields_changed.emit(("stop fill fraction",))

    def set_round_across_beam(self, checked: bool) -> None:
        """The "Round across the beam" box was ticked or cleared."""
        self.model.set_field_value(
            self.model.state.selected_field_index, "round_across_beam", checked
        )
        self.fields_changed.emit(("round across beam",))

    def set_fields_fill_stop(self, fill: bool) -> None:
        """The box was ticked or cleared."""
        self.model.set_fields_fill_stop(fill)
        self.fields_changed.emit(None)

    def on_current_row_changed(self, row: int) -> None:
        """Another field was picked in the list: it becomes the selected field."""
        if row < 0:
            return
        self.model.select_field(row)
        self.fill_form(self.model.state.selected_field)
        self.fields_changed.emit(None)

    def on_light_kind_changed(self, _index: int) -> None:
        """The "Light" switch changed: make every field a beam or an object point and take any
        phantom away, or put a phantom under the design and make the fields object points. Say
        why if that is refused. A light guide switched off stays off even then (its user's own
        light is back), so the window is told of the change either way."""
        kind = self.light_kind_box.currentData()
        state = self.model.state
        guide = state.light_guide
        guide_cleared = guide is not None and kind != GUIDE_LIGHT
        if guide is not None and guide_cleared:
            # Kept for when it is chosen again (Rob, 261209: switching away lost his settings)
            self.guide_set_aside = (guide, state.beam_profile)
            self.model.clear_light_guide()  # the user's fields come back
        applied = self._apply_light_kind(kind)
        self.refresh()  # on a refusal, the switch shows the light as it is
        if applied or guide_cleared:
            self.fields_changed.emit(None)

    def _apply_light_kind(self, kind: object) -> bool:
        """Make the light of this kind (``on_light_kind_changed``); False, having said why
        where there is something to say, if that is refused."""
        had_phantom = self.model.state.tissue_phantom is not None
        if kind == GUIDE_LIGHT:
            if had_phantom and not self.phantom_editor.switch_off():
                return False
            try:
                if self.guide_set_aside is None:
                    self.model.set_light_guide()
                else:
                    guide, profile = self.guide_set_aside
                    self.model.set_light_guide(
                        guide.diameter_mm, guide.numerical_aperture, guide.rays
                    )
                    self.model.set_beam_profile(profile)
            except ValueError as error:
                self.refused.emit(str(error))
                return False
            return True
        if kind == PHANTOM_LIGHT:
            if not had_phantom and not self.phantom_editor.switch_on():
                return False
            finite_object = True
        else:
            if had_phantom and not self.phantom_editor.switch_off():
                return False
            finite_object = bool(kind)
        try:
            self.model.set_finite_object(finite_object)
        except ValueError as error:
            if kind == PHANTOM_LIGHT and not had_phantom:
                self.phantom_editor.switch_off()  # so that the design is as it was
            self.refused.emit(str(error))
            return False
        return True

    def on_colour_rule_changed(self, _index: int) -> None:
        """Another "Colour by" was chosen."""
        self.model.set_colour_rule(self.colour_rule_box.currentData())
        self.show_colours()
        self.fields_changed.emit(None)

    def add_field(self) -> None:
        """Add a copy of the selected field and select it; with a light guide, whose fields
        are made for it, ask for a wavelength to add instead."""
        if self.model.state.light_guide is not None:
            self.ask_for_new_wavelength()
            return
        self.model.add_field()
        self.refresh()
        self.fields_changed.emit(None)

    def ask_for_wavelengths(self) -> None:
        """Ask for the wavelengths (nm, separated by commas) every angle is to have."""
        current = list(dict.fromkeys(light.wavelength_nm for light in self.model.state.fields))
        text, accepted = QInputDialog.getText(
            self,
            "Wavelengths",
            "Wavelengths in nm, separated by commas.\nEvery angle (or object point) is traced at each:",
            # In full: a wavelength shown rounded would no longer match its fields.
            text=", ".join(f"{wavelength:.10g}" for wavelength in current),
        )
        if accepted:
            self.set_wavelengths_from_text(text)

    def ask_for_new_wavelength(self) -> None:
        """Ask for one more wavelength (nm) and add it."""
        text, accepted = QInputDialog.getText(self, "Add a wavelength", "Wavelength in nm:")
        if accepted and text.strip():
            current = dict.fromkeys(light.wavelength_nm for light in self.model.state.fields)
            every = ", ".join(f"{wavelength:.10g}" for wavelength in current)
            self.set_wavelengths_from_text(f"{every}, {text}")

    def set_wavelengths_from_text(self, text: str) -> None:
        """Give every angle the wavelengths in this text (nm, separated by commas or spaces),
        or say why not."""
        low, high = WAVELENGTH_CONTROL.box_range
        try:
            wavelengths = [float(word) for word in text.replace(",", " ").split()]
            if any(not low <= wavelength <= high for wavelength in wavelengths):
                raise ValueError(f"each must be from {low:g} to {high:g} nm, as in the form")
            self.model.set_field_wavelengths(wavelengths)
        except ValueError as error:
            self.refused.emit(f"Wavelengths not set: {error}")
            return
        self.refresh()
        self.fields_changed.emit(None)

    def remove_selected_fields(self) -> None:
        """Remove every field selected in the list, or with a light guide every wavelength
        (one always remains)."""
        if self.model.state.light_guide is not None:
            gone = set(self.selected_guide_wavelengths())
            current = dict.fromkeys(light.wavelength_nm for light in self.model.state.fields)
            kept = [wavelength for wavelength in current if wavelength not in gone]
            self.set_wavelengths_from_text(", ".join(f"{wavelength:.10g}" for wavelength in kept))
            return
        rows = [index.row() for index in self.field_list.selectedIndexes()]
        self.model.remove_fields(rows)
        self.refresh()
        self.fields_changed.emit(None)

    def set_field_value(self, attribute: str, value: float) -> None:
        """A slider or box changed: apply the value to the selected field straight away, or
        say why not (e.g. a black box has no data at that wavelength) and show the field's
        value again."""
        try:
            self.model.set_field_value(self.model.state.selected_field_index, attribute, value)
        except ValueError as error:
            self.fill_form(self.model.state.selected_field)
            self.refused.emit(str(error))
            return
        self.show_colours()  # a colour rule may follow this value
        self.fields_changed.emit(("field", self.model.state.selected_field_index, attribute))

    def set_table_value(self, rows: list[int], attribute: str, value: float) -> None:
        """A value was typed in the table: give it to those fields, all of them or, if one
        refuses it, none, saying why."""
        try:
            self.model.set_fields_value(rows, attribute, value)
        except ValueError as error:
            self.refused.emit(str(error))
            return
        self.fill_form(self.model.state.selected_field)
        self.show_colours()
        self.field_list.viewport().update()
        self.fields_changed.emit(None)

    def on_guide_rays_changed(self, _index: int) -> None:
        """Another choice of what the light guide draws."""
        self.model.set_light_guide(rays=self.guide_rays_box.currentData())
        self.fields_changed.emit(("light guide", "rays"))

    def set_guide_value(self, attribute: str, value: float) -> None:
        """The light guide's core diameter or NA changed: its points follow, or say why not."""
        setting: dict[str, Any] = {attribute.removeprefix(GUIDE_PREFIX): value}
        try:
            self.model.set_light_guide(**setting)
        except ValueError as error:
            self.fill_form(self.model.state.selected_field)
            self.refused.emit(str(error))
            return
        self.show_colours()
        # A run of steps of one value is one step to undo.
        self.fields_changed.emit(("light guide", attribute))

    def set_drawn_ray_count(self, ray_count: int | None) -> None:
        """The window draws ``ray_count`` rays per field in place of the design's (None: the
        design's again); the design is not changed."""
        self.drawn_ray_count = ray_count
        self.show_ray_count()

    def set_rays_per_field(self, ray_count: int) -> None:
        """The ray count changed: apply it. An even number typed becomes the next odd one."""
        if ray_count % 2 == 0:
            self.rays_box.setValue(ray_count + 1)  # calls this again; the maximum is odd
            return
        self.model.set_rays_per_field(ray_count)
        self.fields_changed.emit(("rays per field",))

    def choose_colour(self) -> None:
        """Let the user pick the selected field's colour in the full colour picker."""
        shown = field_colours(self.model.state)[self.model.state.selected_field_index]
        colour = QColorDialog.getColor(QColor(shown), self, "Field colour")
        if colour.isValid():
            self.set_colour(colour.name())

    def set_colour(self, colour: str) -> None:
        """Give the selected field a colour of the user's own ("My choice")."""
        self.model.set_field_colour(self.model.state.selected_field_index, colour)
        self.show_colours()
        self.fields_changed.emit(None)
