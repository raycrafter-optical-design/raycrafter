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
The selected beam or object point has number boxes beside an interactive source sketch.
Ray settings opens the beam profile, colouring and ray count controls. The field that is current in the list
is also the one the single-field analyses use.

"Scan mirror" puts one on the source plane (``raycrafter.core.scan_mirror``), and the
panel then describes its scan: the "Width" and "Angle" rows give way to the mirror's minor
axis and the largest scan angle, the offset is greyed out, the list shows the beams the scan
makes, and below the box are the number of angles and the mirror's thickness. The room for
these is kept while they are hidden, so that nothing moves.

For a beam, the "Round across the beam" box (``BeamField.round_across_beam``) measures its
width across the beam itself. Its row is taken by the scan mirror's "Underfilled" box and laser
diameter (``ScanMirror.underfilled``) while there is a mirror, and by "Fill ... % of the stop"
(``OpticalState.stop_fill_fraction``) while the fields fill the stop.

"Colour by" chooses how the whole design is coloured (``raycrafter.core.field_colours``):
"Automatic" lets the rule follow the fields, and says which rule it has in force.
The hue strip and the colour-wheel button give the current field a colour of the user's
own, which switches to "My choice".

Every change is applied to the model at once. While a slider, sketch handle or the hue strip is held,
``is_dragging`` is True, so that the window leaves the slower work until it is released.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from PyQt6.QtCore import QPointF, QRect, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QConicalGradient, QIcon, QPainter, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from raycrafter import palette
from raycrafter.core import scanners
from raycrafter.core.analysis import StopSetValues
from raycrafter.core.beam_profile import FILL_FACTOR_RANGE, is_gaussian
from raycrafter.core.field_colours import (
    AUTOMATIC,
    available_rules,
    field_colours,
    wavelength_colours,
)
from raycrafter.core.light_guide import DIAMETER_RANGE_MM, cone_half_angle_deg
from raycrafter.core.materials import material_label
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import field_name
from raycrafter.core.scan_mirror import (
    ANGLE_COUNT_RANGE,
    LASER_DIAMETER_RANGE_MM,
    MINOR_DIAMETER_RANGE_MM,
    SCAN_ANGLE_RANGE_DEG,
    THICKNESS_RANGE_MM,
)
from raycrafter.core.state import (
    MAX_RAYS_PER_FIELD,
    MIN_RAYS_PER_FIELD,
    AnyField,
    BeamField,
    BeamProfile,
    ColourRule,
    GuideRays,
    LightGuide,
    ObjectPoint,
    OpticalState,
)
from raycrafter.core.stop import STOP_FILL_RANGE, stop_index
from raycrafter.gui.bar_controls import BOX_HEIGHT_PX, SLIM_PROPERTY
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.fibre_sketch import FibreSketch
from raycrafter.gui.field_sketch import FieldSketch
from raycrafter.gui.hue_strip import HueStrip
from raycrafter.gui.phantom_editor import PhantomEditor
from raycrafter.gui.scaled_slider import CentredSlider, ScaledSlider
from raycrafter.gui.style import section_label
from raycrafter.gui.undo_keys import leave_undo_keys_to_window

SWATCH_SIZE_PX = 12  # the colour square beside each field in the list
COLOUR_RULE_BOX_WIDTH_PX = 206
LIST_WIDTH_PX = 110
VALUE_BOX_WIDTH_PX = 82
RAYS_BOX_WIDTH_PX = 70
# Every drop-down and number box here is as slim as the context bar's: the panel must fit a
# 13-inch screen with no box cut off (tests/test_integration/gui/test_field_editor_fit.py)
COMBO_HEIGHT_PX = BOX_HEIGHT_PX
SPIN_BOX_HEIGHT_PX = BOX_HEIGHT_PX
ROW_SPACING_PX = 4  # between the rows of values, and of settings
# Reserve room for the six beam values alongside the sketch.
VALUE_ROWS = 6
VALUES_HEIGHT_PX = VALUE_ROWS * SPIN_BOX_HEIGHT_PX + (VALUE_ROWS - 1) * ROW_SPACING_PX
# Of a styled number box (``_size_box``), the width besides its text: the arrows' 18 px of
# padding, the border and a little room
STYLED_BOX_EXTRA_PX = 30
LIGHT_BOX_WIDTH_PX = 215  # these two are the least: wider if the font needs it
PROFILE_BOX_WIDTH_PX = 105
QWIDGETSIZE_MAX = 16_777_215  # Qt's "no maximum" (PyQt6 has no name for it)
FILL_BOX_WIDTH_PX = 74  # holds "10.00×" with its arrows
WHEEL_BUTTON_SIZE_PX = BOX_HEIGHT_PX
STRIP_BUTTON_SIZE_PX = (18, 15)  # the small square "+" and "-" under the list

VIGNETTING_TIP = (
    "Zemax's vignetting factors for this beam, from the imported ZMX file: VDX and VDY move\n"
    "the window of the pupil its rays are taken from, VCX and VCY narrow it, VAN turns it.\n"
    "RayCrafter otherwise finds the light that gets through itself, so they only matter where\n"
    "the file's window is narrower than the apertures. They are not edited here."
)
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


@dataclass(frozen=True)
class ValueControl:
    """The slider and box of one value of a field.

    Attributes
    ----------
    attribute : str
        The field's attribute, e.g. ``"angle_deg"``.
    label : str
        Shown beside the slider.
    slider_range : (float, float)
        The values at the slider's ends. A range centred on zero gets a slider that snaps
        to zero.
    box_range : (float, float)
        What the box accepts: wider than the slider's range.
    step : float
        What one press of the box's arrows changes.
    decimals : int
        Decimal places shown and kept.
    exponent : float
        Of the slider's power law: above 1 gives small values more room.
    tip : str
        The tooltip of the row, if it needs one.
    """

    attribute: str
    label: str
    slider_range: tuple[float, float]
    box_range: tuple[float, float]
    step: float
    decimals: int
    exponent: float = 1.0
    tip: str = ""

    def make_slider(
        self, slider_width_px: int | None = None, box_width_px: int | None = None
    ) -> ScaledSlider:
        """A new slider and box for this value; the slider fills its room unless given a
        width."""
        box_width_px = box_width_px or VALUE_BOX_WIDTH_PX
        low, high = self.slider_range
        slider: ScaledSlider
        if low == -high:
            slider = CentredSlider(
                high,
                self.box_range,
                suffix="",
                decimals=self.decimals,
                slider_width_px=slider_width_px,
                box_width_px=box_width_px,
            )
        else:
            slider = ScaledSlider(
                high,
                self.exponent,
                self.box_range,
                suffix="",
                slider_minimum=low,
                minimum_size=low,
                decimals=self.decimals,
                slider_width_px=slider_width_px,
                box_width_px=box_width_px,
            )
        slider.box.setSingleStep(self.step)
        return slider


WAVELENGTH_CONTROL = ValueControl(
    "wavelength_nm", "Wavelength (nm)", (400.0, 1100.0), (300.0, 2000.0), 5.0, 0
)
BEAM_CONTROLS = [
    ValueControl("diameter_mm", "Width (mm)", (0.1, 50.0), (0.1, 200.0), 1.0, 1, exponent=2.0),
    ValueControl("angle_deg", "Angle (deg)", (-10.0, 10.0), (-45.0, 45.0), 0.1, 1),
    ValueControl("vergence_dioptres", "Vergence (D)", (-5.0, 5.0), (-50.0, 50.0), 0.05, 2),
    ValueControl("offset_mm", "Offset y (mm)", (-25.0, 25.0), (-100.0, 100.0), 0.5, 1),
    ValueControl("offset_x_mm", "Offset x (mm)", (-25.0, 25.0), (-100.0, 100.0), 0.5, 1),
    WAVELENGTH_CONTROL,
]
OBJECT_POINT_CONTROLS = [
    ValueControl("height_y_mm", "Height y (mm)", (-25.0, 25.0), (-100.0, 100.0), 0.1, 2),
    ValueControl("height_x_mm", "Height x (mm)", (-25.0, 25.0), (-100.0, 100.0), 0.1, 2),
    ValueControl("numerical_aperture", "NA", (0.001, 0.8), (0.001, 0.95), 0.01, 3),
    WAVELENGTH_CONTROL,
]
# A light guide's own values (#330), named "guide_" + the attribute of ``LightGuide``: its
# points take them. Its wavelengths are set with "λ" (several, so no slider: Rob, 261209).
GUIDE_PREFIX = "guide_"
GUIDE_CONTROLS = [
    ValueControl(
        "guide_diameter_mm",
        "Core diameter (mm)",
        (0.01, 10.0),
        DIAMETER_RANGE_MM,
        0.05,
        3,
        exponent=2.0,
    ),
    ValueControl("guide_numerical_aperture", "NA", (0.01, 0.8), (0.001, 0.95), 0.01, 3),
]
# The values the aperture stop sets for a field that fills it.
STOP_SET_ATTRIBUTES = ("diameter_mm", "offset_mm", "numerical_aperture")
# Every value once, in the order of the form (the wavelength is shared).
VALUE_CONTROLS = (
    BEAM_CONTROLS[:-1] + OBJECT_POINT_CONTROLS[:-1] + GUIDE_CONTROLS + [WAVELENGTH_CONTROL]
)

# The scan mirror's values with a slider: (the field's value whose row each takes, control).
MIRROR_CONTROLS = {
    "diameter_mm": ValueControl(
        "minor_diameter_mm",
        "Mirror minor axis (mm)",
        (0.5, 30.0),
        MINOR_DIAMETER_RANGE_MM,
        0.5,
        1,
        exponent=2.0,
    ),
    "angle_deg": ValueControl(
        "max_scan_angle_deg",
        "Max optical scan angle (deg)",
        (0.0, 15.0),
        SCAN_ANGLE_RANGE_DEG,
        0.1,
        1,
        tip="The mirror turns half of this (a galvo's mechanical angle is half the number here).",
    ),
}
# Its other values, with a box only: (attribute, label, what it is).
MIRROR_BOXES = [
    ("angle_count", "Number of angles", "Beams, spread from minus to plus the largest angle"),
    (
        "thickness_mm",
        "Mirror thickness (mm)",
        "The mirror turns about an axis half this behind its face (0: on the face)",
    ),
]
LASER_TIP = "The underfilled laser beam's width across itself, in mm (the beams have it)"
UNDERFILLED_TIP = (
    "The laser is narrower than the mirror: a round beam of the diameter below at every angle,\n"
    "cut by the mirror's face only where it is too small. Cleared: the laser overfills the\n"
    "mirror, whose outline sets each beam."
)

# The beam profile's drop-down beside it: (text, profile) per item.
PROFILES = [("Uniform", BeamProfile.UNIFORM), ("Gaussian", BeamProfile.GAUSSIAN)]
GUIDE_RAYS = [
    ("Cones", GuideRays.POINTS),
    ("Beams", GuideRays.DIRECTIONS),
]
GUIDE_RAYS_LONG_NAMES = {
    GuideRays.POINTS: "Cones from points of the core",
    GuideRays.DIRECTIONS: "Beams across the core",
}
GUIDE_RAYS_TIP = (
    "Rays: what the light guide draws; the light delivered is the same.\n"
    "Cones: each of three points of the core sends out its cone.\n"
    "Beams: three beams, each from across the whole core, straight ahead and at the cone's\n"
    "edge up and down. Their rays run parallel, so a lens focuses each beam to a point:\n"
    "in Koehler illumination, where the field diaphragm is imaged."
)

# The "Light" switch: (text, data) per item. The data is False for beams, True for a finite
# object, and PHANTOM_LIGHT for the tissue phantom (beta: Rob, 2026-12-08; where the beta text
# goes is still to be decided).
PHANTOM_LIGHT = "tissue_phantom"
GUIDE_LIGHT = "light_guide"  # #330
LIGHT_KINDS = [
    ("Beams (object at infinity)", False),
    ("Object points (finite object)", True),
    ("Light guide (fibre end)", GUIDE_LIGHT),
    ("Tissue phantom (beta)", PHANTOM_LIGHT),
]


def controls_of(light: AnyField, state: OpticalState | None = None) -> list[ValueControl]:
    """The values that can be set for a field of this kind (in ``state``: a light guide's
    points have the guide's values)."""
    if state is not None and state.light_guide is not None:
        return GUIDE_CONTROLS
    return OBJECT_POINT_CONTROLS if isinstance(light, ObjectPoint) else BEAM_CONTROLS


def control_value(control: ValueControl, light: AnyField, state: OpticalState) -> float:
    """The value a control shows: the field's, or the light guide's for its own."""
    if control.attribute.startswith(GUIDE_PREFIX):
        assert state.light_guide is not None
        return getattr(state.light_guide, control.attribute.removeprefix(GUIDE_PREFIX))
    return getattr(light, control.attribute)


def automatic_colour_text(state: OpticalState) -> str:
    """What "Colour by" calls the automatic choice: "Automatic (by angle)" while it is on, with
    the rule it has in force (#284), and "Automatic" while it is off."""
    if not state.colour_rule_automatic:
        return "Automatic"
    rule = colour_rule_text(state.colour_rule, state.has_finite_object)
    return f"Automatic (by {rule.lower()})"


def colour_rule_text(rule: ColourRule, finite_object: bool) -> str:
    """What "Colour by" calls a rule."""
    texts = {
        ColourRule.WAVELENGTH: "Wavelength",
        ColourRule.ANGLE: "Position" if finite_object else "Angle",
        ColourRule.OFFSET: "Offset",
        ColourRule.CUSTOM: "My choice",
    }
    return texts[rule]


def colour_wheel_icon(size_px: int = 64) -> QIcon:
    """A colour wheel."""
    pixmap = QPixmap(size_px, size_px)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    wheel = QConicalGradient(QPointF(size_px / 2, size_px / 2), 0)
    for step in range(7):
        wheel.setColorAt(step / 6, QColor.fromHsv(int(step / 6 * 359) % 360, 255, 255))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(wheel))
    margin = size_px * 0.06
    painter.drawEllipse(QRectF(margin, margin, size_px - 2 * margin, size_px - 2 * margin))
    painter.end()
    return QIcon(pixmap)


def colour_swatch(colour: str) -> QIcon:
    """A small filled square of the given colour, for the field list."""
    pixmap = QPixmap(SWATCH_SIZE_PX, SWATCH_SIZE_PX)
    pixmap.fill(QColor(colour))
    return QIcon(pixmap)


def show_slider_value(slider: ScaledSlider, control: ValueControl, value: float) -> None:
    """Show a value without it counting as an edit, widening the box's range to hold it."""
    minimum, maximum = control.box_range
    slider.box.blockSignals(True)
    slider.box.setRange(min(minimum, value), max(maximum, value))
    slider.box.blockSignals(False)
    slider.set_value(value)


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


class FieldRowDelegate(QStyledItemDelegate):
    """Draw the field list as a table while preserving its selection and keyboard behaviour."""

    def __init__(self, model: OpticalModel, parent: QListWidget) -> None:
        super().__init__(parent)
        self.model = model

    def sizeHint(self, option, index) -> QSize:
        return QSize(0, max(21, option.fontMetrics.height() + 4))

    def paint(self, painter, option, index) -> None:
        if index.row() >= len(self.model.state.fields):
            return
        field = self.model.state.fields[index.row()]
        cells = (
            (f"{field.height_y_mm:g} mm", f"{field.numerical_aperture:g}")
            if isinstance(field, ObjectPoint)
            else (f"{field.diameter_mm:g} mm", f"{field.angle_deg:g}°")
        )
        texts = (index.data(), f"{field.wavelength_nm:g} nm", *cells)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        painter.save()
        if selected:
            painter.fillRect(option.rect, QColor(palette.WINDOW))
            painter.fillRect(
                QRect(option.rect.x(), option.rect.y(), 2, option.rect.height()),
                QColor(palette.TEXT_SECONDARY),
            )
        elif option.state & QStyle.StateFlag.State_MouseOver:
            painter.fillRect(option.rect, QColor(palette.PANEL))
        painter.setPen(QColor(palette.TEXT))
        left = option.rect.x()
        width = option.rect.width()
        icon = index.data(Qt.ItemDataRole.DecorationRole)
        if isinstance(icon, QIcon):
            icon.paint(painter, QRect(left + 4, option.rect.center().y() - 6, 12, 12))
        for column, (start, end) in enumerate(zip((0, 0.31, 0.56, 0.79), (0.31, 0.56, 0.79, 1))):
            inset = 20 if column == 0 else 3
            rect = QRect(
                left + round(start * width) + inset,
                option.rect.y(),
                max(0, round((end - start) * width) - inset - 3),
                option.rect.height(),
            )
            text = option.fontMetrics.elidedText(
                texts[column], Qt.TextElideMode.ElideRight, rect.width()
            )
            painter.drawText(rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
        painter.restore()


class FieldEditor(QWidget):
    """The current field's values, the list of fields, and the colour and ray settings.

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
    """

    fields_changed = pyqtSignal(object)
    drag_finished = pyqtSignal()
    refused = pyqtSignal(str)

    def __init__(self, model: OpticalModel) -> None:
        super().__init__()
        self.model = model
        self.phantom_editor = PhantomEditor(model)  # the window connects its signals
        # The light guide and its profile last switched off, put back when chosen again
        self.guide_set_aside: tuple[LightGuide, BeamProfile] | None = None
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
        self.bottom_part = QWidget()
        bottom = QVBoxLayout(self.bottom_part)
        bottom.setContentsMargins(0, 0, 0, 0)
        bottom.setSpacing(4)
        self.guide_list_slot = QHBoxLayout()
        self.guide_list_slot.setAlignment(Qt.AlignmentFlag.AlignTop)
        bottom.addLayout(self.guide_list_slot)
        self.settings_layout = self._build_settings()
        self.settings_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.settings_panel = QWidget()
        self.settings_panel.setLayout(self.settings_layout)
        self.settings_layout.setContentsMargins(0, 0, 0, 0)
        self.settings_panel.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self.guide_list_slot.addWidget(self.settings_panel, stretch=1)
        self.ray_settings_button = QPushButton()
        self.ray_settings_button.setCheckable(True)
        self.ray_settings_button.setStyleSheet(
            f"QPushButton {{ text-align: left; border: none; padding: 3px; }}"
            f"QPushButton:hover {{ background: {palette.PANEL}; }}"
        )
        self.ray_settings_button.toggled.connect(self._show_settings)
        self.settings_summary = QLabel()
        self.settings_summary.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.settings_summary.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.settings_summary.setStyleSheet(f"color: {palette.TEXT_SECONDARY};")
        self.settings_header = QWidget()
        self.settings_header.setObjectName("raySettingsHeader")
        self.settings_header.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.settings_header.setStyleSheet(
            f"QWidget#raySettingsHeader {{ border-top: 1px solid {palette.BORDER_SOFT}; }}"
        )
        header_layout = QHBoxLayout(self.settings_header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.addWidget(self.ray_settings_button)
        header_layout.addWidget(self.settings_summary, 1)
        bottom.insertWidget(0, self.settings_header)
        self.settings_profile_slot = QVBoxLayout()
        self.settings_layout.insertLayout(0, self.settings_profile_slot)
        bottom.addWidget(self.fibre_sketch, stretch=1)
        bottom.addStretch(1)
        layout.addWidget(self.bottom_part, stretch=1)
        self.editor_layout = layout
        self.refresh()
        # The initial form is assembled before its mode-specific rows and sliders are hidden.
        # Refresh the nested minimum sizes before the window measures the editor.
        self.fields_row.invalidate()
        self.values_page.layout().invalidate()
        self.values_page.updateGeometry()
        self.values_stack.updateGeometry()
        self.editor_layout.invalidate()

    def minimum_width_for_modes(self) -> int:
        """Keep the widest source mode (fibre list beside its settings) usable."""
        margins = self.editor_layout.contentsMargins()
        guide_width = (
            LIST_WIDTH_PX
            + self.settings_panel.minimumSizeHint().width()
            + self.guide_list_slot.spacing()
            + margins.left()
            + margins.right()
        )
        return max(self.minimumSizeHint().width(), guide_width)

    def fit_list_height(self, available_height: int) -> None:
        """Grow the field list to four rows, then scroll independently."""
        row = max(21, self.field_list.fontMetrics().height() + 4)
        guide = self.model.state.light_guide is not None
        rows = 4 if guide else min(4, max(1, len(self.model.state.fields)))
        self.list_stack.setFixedHeight(rows * row + 2)

    def _edit_from_sketch(self, attribute: str, value: float) -> None:
        """Use the existing number box's range, precision and model setter."""
        box = self.value_boxes[attribute]
        if box.isEnabled():
            box.setValue(value)

    def _show_settings(self, opened: bool) -> None:
        """Switch the field values for the secondary ray controls in the same space."""
        state = self.model.state
        guide = state.light_guide is not None
        phantom = state.tissue_phantom is not None
        mirror = state.scan_mirror.enabled
        self.bottom_part.layout().setStretch(self.bottom_part.layout().count() - 1, int(not guide))
        self.settings_header.setVisible(not guide and not phantom)
        self.settings_summary.setVisible(not opened and not mirror)
        self.settings_panel.setVisible(guide or opened or mirror)
        self.form_panel.setVisible(guide or not opened or mirror)
        self.sketch_panel.setVisible(not guide and not phantom and not opened and not mirror)
        self.values_stack.setVisible(phantom or guide or not opened or mirror)
        self.editor_layout.setStretch(
            self.editor_layout.indexOf(self.bottom_part), int(guide or opened or mirror)
        )
        if guide:
            if self.values_page.layout().indexOf(self.profile_row) < 0:
                self.values_page.layout().insertWidget(0, self.profile_row)
        elif self.settings_profile_slot.indexOf(self.profile_row) < 0:
            self.settings_profile_slot.addWidget(self.profile_row)
        self.profile_row.setVisible(guide or ((opened or mirror) and not state.has_finite_object))
        self._update_settings_summary()
        self.set_values_height()

    def _update_settings_summary(self) -> None:
        state = self.model.state
        prefix = "▾  " if self.ray_settings_button.isChecked() else "▸  "
        colour = colour_rule_text(state.colour_rule, state.has_finite_object)
        summary = f"{state.rays_per_field} rays · {colour.lower()}"
        if not state.has_finite_object:
            profile = self.profile_box.currentText()
            if is_gaussian(state):
                profile += f" {state.gaussian_fill_factor:.2f}×"
            summary = profile + " · " + summary
        self.ray_settings_button.setText(prefix + "Ray settings")
        self.settings_summary.setText(summary)
        self.settings_summary.setToolTip(summary)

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
            "fills, or a scan mirror at rest), as the fill factor beside it says."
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
        light_row.setContentsMargins(0, 0, 0, 0)
        light_row.setSpacing(8)
        light_row.addWidget(section_label("Light"))
        light_row.addWidget(self.light_kind_box, 1)
        profile_row = QHBoxLayout()
        profile_row.setContentsMargins(0, 0, 0, 0)
        profile_row.setSpacing(4)
        profile_row.addWidget(self.profile_box, 1)
        profile_row.addWidget(self.guide_rays_box)
        profile_row.addWidget(self.fill_group)
        self.value_sliders: dict[str, ScaledSlider] = {}
        self.mirror_sliders: dict[str, ScaledSlider] = {}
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
            self.form.addRow(control.label, slider)
            slider.slider.setVisible(control.attribute.startswith(GUIDE_PREFIX))
            slider.box.setToolTip(
                {"offset_mm": "Offset in y", "offset_x_mm": "Offset in x"}.get(
                    control.attribute, control.label
                )
            )
            if control.attribute in MIRROR_CONTROLS:
                self._add_mirror_slider(MIRROR_CONTROLS[control.attribute])
        self.value_boxes = {name: slider.box for name, slider in self.value_sliders.items()}
        # Tilt in x, which a ZMX import's galvo beams have: shown, not edited here.
        self.tilt_x_label = QLabel()
        self.tilt_x_label.setToolTip(
            "The beam also leans to the side (x), out of the side view. It comes from an\n"
            "imported ZMX file (a tilted galvo's beams). Set it from a script: set_field."
        )
        self.form.addRow(self.tilt_x_label)
        # Zemax's vignetting factors, which a ZMX import's beams may have: shown, not edited.
        self.vignetting_label = QLabel()
        self.vignetting_label.setWordWrap(True)
        self.vignetting_label.setToolTip(VIGNETTING_TIP)
        self.form.addRow(self.vignetting_label)
        # These are in the settings, under the checkboxes: "Round across the beam" or, with a
        # scan mirror, "Underfilled", and "Fill ... % of the stop".
        self.beam_shape_row = self._build_beam_shape_row()
        self.fill_fraction_row = self._build_fill_fraction_row()

        values_page = QWidget()
        page_layout = QVBoxLayout(values_page)
        page_layout.setContentsMargins(0, 0, 0, 0)
        self.profile_row = QWidget()
        self.profile_row.setLayout(profile_row)
        page_layout.addWidget(self.profile_row)
        self.form_panel = QWidget()
        self.form_panel.setLayout(self.form)
        self.sketch_panel = QWidget()
        sketch_layout = QVBoxLayout(self.sketch_panel)
        sketch_layout.setContentsMargins(0, 0, 0, 0)
        sketch_layout.setSpacing(2)
        views = QHBoxLayout()
        views.setSpacing(0)
        views.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.view_buttons = QButtonGroup(self)
        for index, text in enumerate(("Side view", "End view")):
            button = QPushButton(text)
            button.setObjectName("modeButton")
            button.setProperty("position", "first" if index == 0 else "last")
            button.setCheckable(True)
            button.setChecked(index == 0)
            button.setFixedHeight(BOX_HEIGHT_PX)
            self.view_buttons.addButton(button, index)
            views.addWidget(button)
        sketch_layout.addLayout(views)
        self.field_sketch = FieldSketch(
            lambda name: self.value_sliders[name].value(),
            lambda name: self.value_sliders[name].isEnabled(),
        )
        self.view_buttons.idClicked.connect(lambda index: self.field_sketch.set_view(bool(index)))
        self.field_sketch.changed.connect(self._edit_from_sketch)
        self.field_sketch.drag_finished.connect(self.drag_finished.emit)
        sketch_layout.addWidget(self.field_sketch, 1)
        self.sketch_hint = QLabel("Drag a circle to adjust")
        self.sketch_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.sketch_hint.setStyleSheet(f"color: {palette.TEXT_MUTED}; font-size: 11px")
        self.field_sketch.hint_changed.connect(
            lambda hint: self.sketch_hint.setText(hint or "Drag a circle to adjust")
        )
        sketch_layout.addWidget(self.sketch_hint)
        fields_row = QHBoxLayout()
        self.fields_row = fields_row
        fields_row.setContentsMargins(0, 0, 0, 0)
        fields_row.setSpacing(8)
        fields_row.addWidget(self.form_panel)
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
        settings, under the "Fields fill the stop" box, in the row the mirror's boxes share."""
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

    def _build_beam_shape_row(self) -> QWidget:
        """The "Round across the beam" box, or the scan mirror's "Underfilled" row in its
        place; the row keeps its room while neither shows."""
        self.round_box = QCheckBox("Round across the beam")
        self.round_box.toggled.connect(self.set_round_across_beam)
        self.underfilled_row = self._build_underfilled_row()
        # Laid out by their own outlines, as the number boxes are: macOS's room round a native
        # checkbox would push the laser's box out of the bottom of the row.
        for widget in (self.round_box, self.underfilled_box, self.underfilled_row):
            widget.setAttribute(Qt.WidgetAttribute.WA_LayoutUsesWidgetRect)
        row = QWidget()
        row.setFixedHeight(SPIN_BOX_HEIGHT_PX)
        # Its width never sets the window's least: both of its boxes show for a moment while
        # the panel is first filled, and the window then stayed that wide.
        row.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.round_box)
        layout.addWidget(self.underfilled_row)
        layout.addStretch(1)
        return row

    def _build_underfilled_row(self) -> QWidget:
        """The scan mirror's "Underfilled" box and the laser's diameter beside it, in the row
        that the "Round across the beam" box has while there is no mirror."""
        self.underfilled_box = QCheckBox("Underfilled")
        self.underfilled_box.setToolTip(UNDERFILLED_TIP)
        self.underfilled_box.toggled.connect(
            lambda checked: self.set_mirror_value("underfilled", checked)
        )
        laser_box = QDoubleSpinBox()
        laser_box.setDecimals(2)
        laser_box.setRange(*LASER_DIAMETER_RANGE_MM)
        laser_box.setSingleStep(0.5)
        laser_box.setPrefix("Laser ")
        _size_box(laser_box)
        laser_box.setSuffix(" mm")
        laser_box.setKeyboardTracking(False)  # wait for the whole number
        laser_box.setToolTip(LASER_TIP)
        leave_undo_keys_to_window(laser_box)
        laser_box.valueChanged.connect(
            lambda value: self.set_mirror_value("laser_diameter_mm", value)
        )
        self.laser_box = laser_box
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.underfilled_box)
        layout.addWidget(laser_box)
        layout.addStretch(1)
        return row

    def _add_mirror_slider(self, control: ValueControl) -> None:
        """A row for one of the scan mirror's values, shown while it is on."""
        slider = control.make_slider()
        slider.value_changed.connect(
            lambda value, attribute=control.attribute: self.set_mirror_value(attribute, value)
        )
        slider.drag_finished.connect(self.drag_finished.emit)
        _size_slider(slider)
        self.mirror_sliders[control.attribute] = slider
        label = QLabel(control.label)
        for widget in (label, slider):  # a ScaledSlider passes it to its parts
            widget.setToolTip(control.tip)
        self.form.addRow(label, slider)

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
        return group

    def _add_mirror_boxes(self, grid: QGridLayout, first_row: int) -> None:
        """The mirror’s boxes, in rows at the bottom of the settings."""
        self.mirror_boxes: dict[str, QSpinBox | QDoubleSpinBox] = {}
        self.mirror_box_rows: list[tuple[QLabel, QSpinBox | QDoubleSpinBox]] = []
        for row, (attribute, text, tip) in enumerate(MIRROR_BOXES, start=first_row):
            box: QSpinBox | QDoubleSpinBox
            if attribute == "angle_count":
                box = QSpinBox()
                box.setRange(*ANGLE_COUNT_RANGE)
            else:
                box = QDoubleSpinBox()
                box.setDecimals(2)
                box.setRange(*THICKNESS_RANGE_MM)
                box.setSingleStep(0.5)
            box.setKeyboardTracking(False)  # wait for the whole number
            box.setFixedWidth(VALUE_BOX_WIDTH_PX)
            _size_box(box)
            box.setToolTip(tip)
            leave_undo_keys_to_window(box)
            box.valueChanged.connect(
                lambda value, attribute=attribute: self.set_mirror_value(attribute, value)
            )
            label = QLabel(text)
            grid.addWidget(label, row, 0)
            grid.addWidget(box, row, 1, Qt.AlignmentFlag.AlignLeft)
            self.mirror_boxes[attribute] = box
            self.mirror_box_rows.append((label, box))

    def _build_field_list(self) -> QVBoxLayout:
        """The list of fields with its "+" and "-" directly below it."""
        self.field_list = QListWidget()
        self.field_list.setObjectName("fieldTable")
        self.field_list.setItemDelegate(FieldRowDelegate(self.model, self.field_list))
        self.field_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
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
        self.wavelengths_button.setToolTip(
            "Choose the wavelengths: every angle (or object point) is traced at each"
        )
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
        self.column_labels = [QLabel(text) for text in ("Field", "Wavelength", "Width", "Angle")]
        for label, weight in zip(self.column_labels, (31, 25, 23, 21), strict=True):
            headers.addWidget(label, weight)
        column.addWidget(self.table_headings)
        column.addWidget(self.list_stack)
        column.addWidget(self.field_actions, alignment=Qt.AlignmentFlag.AlignLeft)
        self.list_column = column
        self.fit_list_height(0)
        return column

    def _build_settings(self) -> QVBoxLayout:
        """ "Colour by", the hue strip with the colour-wheel button, and the rays per field."""
        self.colour_rule_box = CurrentFirstComboBox()
        _size_drop_down(self.colour_rule_box)
        # Room over "Automatic (by wavelength)" for Linux's wider serif.
        self.colour_rule_box.setMinimumWidth(COLOUR_RULE_BOX_WIDTH_PX)
        self.colour_rule_box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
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
        grid.setColumnStretch(1, 1)
        left = Qt.AlignmentFlag.AlignLeft
        # Across both columns: "Automatic (by wavelength)" is wider than the second column.
        colour_row = QHBoxLayout()
        colour_row.addWidget(QLabel("Colour by"))
        colour_row.addWidget(self.colour_rule_box)
        colour_row.addWidget(self.wheel_button)
        grid.addLayout(colour_row, 0, 0, 1, 3)
        grid.addWidget(QLabel("Rays per field"), 2, 0)
        grid.addWidget(self.rays_box, 2, 1, left)
        self.fill_stop_box = QCheckBox("Fields fill the stop")
        self.fill_stop_box.toggled.connect(self.set_fields_fill_stop)
        self.mirror_box = QCheckBox("Scan mirror")
        self.mirror_box.toggled.connect(self.set_mirror_enabled)
        grid.addWidget(self.fill_stop_box, 3, 0, 1, 3, left)
        grid.addWidget(self.mirror_box, 4, 0, 1, 3, left)
        self.beam_shape_row.layout().removeWidget(self.round_box)
        grid.addWidget(self.round_box, 5, 0, 1, 3, left)
        grid.addWidget(self.beam_shape_row, 6, 0, 1, 3)
        # In the row of the scan mirror's first box: the mirror and the stop do not both set
        # the beams, so one of them is always hidden.
        grid.addWidget(self.fill_fraction_row, 7, 0, 1, 3)
        self._add_mirror_boxes(grid, first_row=7)
        self.fibre_sketch = FibreSketch()

        column = QVBoxLayout()
        column.addLayout(grid)
        return column

    # ------------------------------------------------------------------ showing the fields

    def refresh(self) -> None:
        """Rebuild the list from the model, select the model's selected field, fill the form."""
        state = self.model.state
        self.field_list.blockSignals(True)
        self.field_list.clear()
        for index in range(len(state.fields)):
            self.field_list.addItem(QListWidgetItem(_list_name(state, index)))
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
            self.form.setRowVisible(slider, attribute in shown_attributes)
        for control in shown:
            slider = self.value_sliders[control.attribute]
            show_slider_value(slider, control, control_value(control, light, state))
        self.show_colours()
        self.show_profile()
        self.show_mirror()
        self.show_guide()
        self.fit_list_height(0)
        self._show_settings(self.ray_settings_button.isChecked())

    def show_guide(self) -> None:
        """With a light guide, its drawing below the ray controls, its wavelengths in place of the
        list of fields, and no colour to pick for one field (its colours are its
        wavelengths'); otherwise the list."""
        state = self.model.state
        guide = state.light_guide
        self.list_stack.setCurrentIndex(0 if guide is None else 1)
        self.table_headings.setVisible(guide is None)
        actions_layout = self.list_column if guide is not None else self.light_row
        if actions_layout.indexOf(self.field_actions) < 0:
            actions_layout.addWidget(self.field_actions)
        self.field_actions.setVisible(state.tissue_phantom is None)
        if guide is not None:
            self.list_panel.setFixedWidth(LIST_WIDTH_PX)
            if self.guide_list_slot.indexOf(self.list_panel) < 0:
                self.guide_list_slot.insertWidget(0, self.list_panel)
        else:
            self.list_panel.setMinimumWidth(0)
            self.list_panel.setMaximumWidth(QWIDGETSIZE_MAX)
            if self.editor_layout.indexOf(self.list_panel) < 0:
                self.editor_layout.insertWidget(1, self.list_panel)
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

    light_shown = pyqtSignal()

    def show_light_kind(self, finite_object: bool) -> None:
        """Show the "Light" switch on beams, object points or the design's tissue phantom, and
        the fields' values or the phantom's controls under it, without emitting a change."""
        phantom = self.model.state.tissue_phantom is not None
        guide = self.model.state.light_guide is not None
        self.light_kind_box.blockSignals(True)
        kind = PHANTOM_LIGHT if phantom else GUIDE_LIGHT if guide else finite_object
        self.light_kind_box.setCurrentIndex(self.light_kind_box.findData(kind))
        self.light_kind_box.blockSignals(False)
        self.light_shown.emit()
        self.values_stack.setCurrentIndex(1 if phantom else 0)
        self.bottom_part.setVisible(not phantom)
        self.editor_layout.setStretch(self.editor_layout.indexOf(self.values_stack), int(phantom))
        self.list_panel.setVisible(not phantom)
        self.set_values_height()

    def set_values_height(self) -> None:
        """Reserve room for the illustrated form, or fit the shorter guide form."""
        if self.values_stack.currentWidget() is self.phantom_editor:
            self.values_stack.setMinimumHeight(0)
            self.values_stack.setMaximumHeight(QWIDGETSIZE_MAX)
            return
        needed = self.values_page.minimumSizeHint().height()
        self.values_stack.setFixedHeight(
            needed if self.model.state.light_guide is not None else max(VALUES_HEIGHT_PX, needed)
        )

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
        self.column_labels[2].setText("Height y" if state.has_finite_object else "Width")
        self.column_labels[3].setText("NA" if state.has_finite_object else "Angle")
        self.field_list.viewport().update()
        self.field_sketch.show_field(state.has_finite_object, colours[state.selected_field_index])
        self.colour_rule_box.blockSignals(True)
        automatic_row = self.colour_rule_box.findData(AUTOMATIC)
        self.colour_rule_box.setItemText(automatic_row, automatic_colour_text(state))
        shown = AUTOMATIC if state.colour_rule_automatic else state.colour_rule
        self.colour_rule_box.setCurrentIndex(self.colour_rule_box.findData(shown))
        self.colour_rule_box.blockSignals(False)
        self._update_settings_summary()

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
        # The scan mirror, or scanning mirrors part way along the path, make the fields.
        mirrored = state.scan_mirror.enabled or scanners.has_scanners(state)
        self.remove_button.setEnabled(0 < selected_count < count and not mirrored)

    def is_dragging(self) -> bool:
        """True while the mouse holds a slider, source sketch handle or hue strip."""
        sliders = [*self.value_sliders.values(), *self.mirror_sliders.values()]
        return (
            self.field_sketch.is_dragging()
            or self.hue_strip.is_dragging()
            or any(slider.is_dragging() for slider in sliders)
        )

    # ------------------------------------------------------------------ the beam profile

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

    def on_profile_changed(self, _index: int) -> None:
        """Another beam profile was chosen."""
        self.model.set_beam_profile(self.profile_box.currentData())
        self.fill_group.setVisible(is_gaussian(self.model.state))
        self._update_settings_summary()
        self.fields_changed.emit(None)

    def on_fill_factor_changed(self, value: float) -> None:
        """Another fill factor was typed or stepped to."""
        self.model.set_gaussian_fill_factor(value)
        self._update_settings_summary()
        self.fields_changed.emit(None)

    # ------------------------------------------------------------------ the scan mirror

    def show_mirror(self) -> None:
        """Show the rows and settings that go with the scan mirror, on or off. Cheap enough
        for every redraw."""
        state = self.model.state
        if self.field_list.count() != len(state.fields) or self._scan_labels_changed():
            self.refresh()  # the scan made or removed beams, or turned them
            return
        if self.field_list.currentRow() != state.selected_field_index:
            self.field_list.blockSignals(True)
            self.field_list.setCurrentRow(state.selected_field_index)
            self.field_list.blockSignals(False)
        mirror = state.scan_mirror
        self.mirror_box.setToolTip(
            "A scan mirror turns beams: object points have none"
            if state.has_finite_object
            else "A mirror on the source plane: overfilled by the laser, its outline sets\n"
            "each beam of the scan (or underfilled: see the box below)"
        )
        self.mirror_box.setEnabled(not state.has_finite_object)
        self.mirror_box.blockSignals(True)
        self.mirror_box.setChecked(mirror.enabled)
        self.mirror_box.blockSignals(False)

        beams = not state.has_finite_object
        for field_attribute, control in MIRROR_CONTROLS.items():
            slider = self.mirror_sliders[control.attribute]
            self.form.setRowVisible(
                self.value_sliders[field_attribute], beams and not mirror.enabled
            )
            self.form.setRowVisible(slider, mirror.enabled)
            if not slider.is_dragging():
                show_slider_value(slider, control, getattr(mirror, control.attribute))
        if mirror.enabled:
            for attribute in ("offset_mm", "offset_x_mm"):  # the mirror's beams are centred
                self.value_sliders[attribute].set_value(0.0)
                self.value_sliders[attribute].setEnabled(False)
        else:
            # (the offset in y is enabled by the stop code above, as the stop may set it)
            self.value_sliders["offset_x_mm"].setEnabled(True)
        self.show_round_across_beam()
        self.show_tilt_in_x()
        self.show_vignetting()
        for attribute, box in self.mirror_boxes.items():
            box.blockSignals(True)
            box.setValue(getattr(mirror, attribute))
            box.blockSignals(False)
        for label, box in self.mirror_box_rows:
            label.setVisible(mirror.enabled)
            box.setVisible(mirror.enabled)
        self.underfilled_box.blockSignals(True)
        self.underfilled_box.setChecked(mirror.underfilled)
        self.underfilled_box.blockSignals(False)
        self.underfilled_row.setVisible(beams and mirror.enabled)
        self.laser_box.setEnabled(mirror.underfilled)  # unused while overfilled
        self.laser_box.blockSignals(True)
        self.laser_box.setValue(mirror.laser_diameter_mm)
        self.laser_box.blockSignals(False)
        self.add_button.setEnabled(not mirror.enabled and not scanners.has_scanners(state))
        guide = state.light_guide is not None
        self.add_button.setToolTip(
            "Add a wavelength" if guide else "Add a field: a copy of the selected one"
        )
        self.remove_button.setToolTip(
            "Remove the selected wavelengths" if guide else "Remove the selected fields"
        )
        self.update_remove_button()
        self._show_settings(self.ray_settings_button.isChecked())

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
        not under a scan mirror or while the fields fill the stop, which set the beams. While
        they fill the stop, show the fraction of it they fill instead."""
        state = self.model.state
        light = state.selected_field
        # Another row takes its place while the mirror or the stop sets the beams.
        filling = state.fields_fill_stop
        self.fill_fraction_row.setVisible(filling)
        self.fill_fraction_box.blockSignals(True)
        self.fill_fraction_box.setValue(round(state.stop_fill_fraction * 100))
        self.fill_fraction_box.blockSignals(False)
        shown = isinstance(light, BeamField) and not state.scan_mirror.enabled and not filling
        self.round_box.setVisible(shown)
        self.beam_shape_row.setVisible(isinstance(light, BeamField) and state.scan_mirror.enabled)
        if not isinstance(light, BeamField) or not shown:
            return
        self.round_box.setToolTip(
            "Measure the width across the beam itself, as for a laser beam that a mirror has\n"
            "turned: a tilted beam is then wider than this in y at the source plane (width / cos\n"
            "of the angle). Clear it for a beam cut by a round iris at right angles to the axis,\n"
            "which is how Zemax treats a field angle."
        )
        self.round_box.blockSignals(True)
        self.round_box.setChecked(light.round_across_beam)
        self.round_box.blockSignals(False)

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

    def set_mirror_enabled(self, enabled: bool) -> None:
        """The "Scan mirror" box was ticked or cleared."""
        try:
            self.model.set_scan_mirror(enabled)
        except ValueError as error:  # e.g. a field's angle is beyond what a scan can have
            self.mirror_box.setToolTip(str(error))
            self.show_mirror()
            self.refused.emit(str(error))
            return
        self.refresh()
        self.fields_changed.emit(None)

    def set_mirror_value(self, attribute: str, value: float) -> None:
        """One of the mirror's values was changed."""
        setting: dict[str, Any] = {attribute: value}
        self.model.set_scan_mirror(**setting)
        self.show_mirror()
        self.show_colours()
        # A run of steps of one value is one step to undo.
        self.fields_changed.emit(("scan_mirror", attribute))

    # ------------------------------------------------------------------ the stop

    def show_stop(self, values: StopSetValues | None) -> None:
        """Show whether the fields can fill a stop and do, and, for the selected field, what
        the stop sets: those sliders are greyed out and show the calculated values.

        ``values`` is None when the stop sets nothing for the selected field (the setting is
        off, there is no stop, or the field cannot fill it). Cheap enough for every redraw.
        """
        self.show_profile()
        state = self.model.state
        has_stop = stop_index(state) is not None
        mirrored = state.scan_mirror.enabled
        self.fill_stop_box.setEnabled(has_stop and not mirrored)
        if mirrored:
            tip = "The scan mirror sets the beams"
        elif has_stop:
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
        self.show_mirror()
        self.field_sketch.update()

    def set_fields_fill_stop(self, fill: bool) -> None:
        """The box was ticked or cleared."""
        self.model.set_fields_fill_stop(fill)
        self.fields_changed.emit(None)

    # ------------------------------------------------------------------ user actions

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

    def show_ray_count(self) -> None:
        """Show the design's ray count, or, while the window draws a set number of rays in its
        place ("Colour by height", #360), that number, greyed."""
        drawn = self.drawn_ray_count
        self.rays_box.blockSignals(True)
        self.rays_box.setValue(self.model.state.rays_per_field if drawn is None else drawn)
        self.rays_box.blockSignals(False)
        self.rays_box.setEnabled(drawn is None)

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
        self._update_settings_summary()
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


def _list_name(state: OpticalState, index: int) -> str:
    """A field's name in the list; with scanning mirrors part way along the path (#375) a
    field is a scan position, and its angles follow the name."""
    scan = scanners.scan_label(state, state.fields[index])
    return f"{field_name(index)}  {scan}" if scan else field_name(index)
