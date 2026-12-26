"""The controls of the field editor (``raycrafter.gui.field_editor``): their sizes, the value
each slider sets (``ValueControl``) for each kind of light, the light kinds, beam profiles and
guide rays offered, and the texts and icons of the colour rules.
"""

from __future__ import annotations

from dataclasses import dataclass

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QConicalGradient,
    QIcon,
    QPainter,
    QPixmap,
)

from raycrafter.core import scanner_parts
from raycrafter.core.light_guide import DIAMETER_RANGE_MM
from raycrafter.core.state import (
    AnyField,
    BeamProfile,
    ColourRule,
    GuideRays,
    ObjectPoint,
    OpticalState,
)
from raycrafter.gui.bar_controls import BOX_HEIGHT_PX
from raycrafter.gui.scaled_slider import CentredSlider, ScaledSlider

SWATCH_SIZE_PX = 12  # the colour square beside each field in the list
COLOUR_RULE_BOX_WIDTH_PX = 206
VALUE_BOX_WIDTH_PX = 82
RAYS_BOX_WIDTH_PX = 70
# Every drop-down and number box here is as slim as the context bar's: the panel must fit a
# 13-inch screen with no box cut off (tests/test_integration/gui/test_field_editor_fit.py)
COMBO_HEIGHT_PX = BOX_HEIGHT_PX
SPIN_BOX_HEIGHT_PX = BOX_HEIGHT_PX
ROW_SPACING_PX = 4  # between the rows of values, and of settings
# Object points have fewer settings: their rows are spread out a little more.
OBJECT_ROW_SPACING_PX = 10
# Values that share a row: (the row, the label just before the value's box), in order.
PAIRED_ROWS = {
    "offset_x_mm": ("offset", "x"),
    "offset_mm": ("offset", "y"),
    "guide_diameter_mm": ("guide", "Core ⌀ (mm)"),
    "guide_numerical_aperture": ("guide", "NA"),
}
# The form's label for each shared row (none: the row's own labels say it all).
PAIRED_ROW_LABELS = {"offset": "Offset (mm)", "guide": ""}
PAIR_GAP_PX = 16  # between one value's box and the next value's label
# Around the fibre's drawing: a little above, and a gap below it before the settings.
FIBRE_DRAWING_MARGINS_PX = (0, 4, 0, 12)
FIBRE_DRAWING_HEIGHT_PX = 110
# Reserve room for the six beam values alongside the sketch.
# Of a styled number box (``_size_box``), the width besides its text: the arrows' 18 px of
# padding, the border and a little room
STYLED_BOX_EXTRA_PX = 30
LIGHT_BOX_WIDTH_PX = 215  # these two are the least: wider if the font needs it
POLARISATION_BOX_WIDTH_PX = 128  # holds "Right circular", with room for Linux's serif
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


# The box's range: the ultraviolet to the near infrared; scripts and
# agents may go wider (``fields.WAVELENGTH_RANGE_NM``).
WAVELENGTH_BOX_RANGE_NM = (300.0, 2000.0)
WAVELENGTH_CONTROL = ValueControl(
    "wavelength_nm", "Wavelength (nm)", (400.0, 1100.0), WAVELENGTH_BOX_RANGE_NM, 5.0, 0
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
        "Core ⌀ (mm)",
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
# The values the scanners set (``scanners.SCAN_SET_ATTRIBUTES``) that have a box in the form.
SCAN_LOCKED_ATTRIBUTES = ("angle_deg", "offset_mm", "offset_x_mm")
SCANNERS_SET_TIP = "Set by the scanners"
BEAMS_ONLY_TIP = "Scanners need beams"
# Every value once, in the order of the form (the wavelength is shared).
VALUE_CONTROLS = (
    BEAM_CONTROLS[:-1] + OBJECT_POINT_CONTROLS[:-1] + GUIDE_CONTROLS + [WAVELENGTH_CONTROL]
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


def show_slider_value(
    slider: ScaledSlider, control: ValueControl, value: float, cap: float | None = None
) -> None:
    """Show a value without it counting as an edit, widening the box's range to hold it.

    ``cap`` (the beam width, with catalogue scanners: ``scanner_parts.rated_beam_mm``) ends the
    slider and the box's range there, so that the slider's travel is useful; a value beyond it
    (a script's) is still shown, and the box then takes it. None: the control's usual range.
    """
    minimum, maximum = control.box_range
    slider_maximum = control.slider_range[1]
    if cap is not None and cap > minimum:
        maximum, slider_maximum = cap, min(slider_maximum, cap)
    slider.slider_maximum = slider_maximum
    slider.box.blockSignals(True)
    slider.box.setRange(min(minimum, value), max(maximum, value))
    slider.box.blockSignals(False)
    slider.set_value(value)


def width_cap(attribute: str, state: OpticalState) -> float | None:
    """The cap on a beam's width box and slider (``show_slider_value``): the width the
    catalogue scanners are rated for; None for any other value, or without such scanners."""
    return scanner_parts.rated_beam_mm(state) if attribute == "diameter_mm" else None
