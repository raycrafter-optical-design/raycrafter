"""Colours shared by the GUI and the HTML report, so both look like the same instrument.

Plain hex strings, with no Qt or matplotlib dependency.
"""

import colorsys
import re

import numpy as np

# The interface: sheets of warm paper with sepia ink (a slightly vintage look).
WINDOW = "#eee0c2"  # parchment behind the panels, dialogs and the status bar
BAR = "#e7d5b0"  # the tool palette and the context bar
PANEL = "#f4e8d0"  # frames, table headers and buttons in the context bar
PAPER = "#fbf4e4"  # plot canvases, text boxes and lists
BORDER = "#c9b28a"  # borders of boxes and buttons
BAR_EDGE = "#8f7650"  # edges of the context bar's boxes and buttons, over the bench's grid
BORDER_SOFT = "#dccaa5"  # dividers inside a box
TABLE_RULE = "#e8dbbd"  # faint lines between a table's columns
ROW_ALTERNATE = "#f6eedb"  # every other row of a table, a shade darker than PAPER
HOVER = "#ddc89f"  # a flat button under the pointer
PRESSED = "#d1b887"  # a flat button that is latched on
TEXT = "#3b2f22"  # sepia ink
ON_DARK = "#ffffff"  # lettering over a black picture (the PSF's axis names)
ON_LIGHT = "#000000"  # lettering over a light colour of QUALITY_SCALE
CARD = "#1f1d1c"  # the alignment card's matte black (#448)
CARD_PRINT = "#e6e0d4"  # the lines and lettering printed on the alignment card
TEXT_SECONDARY = "#66553f"  # labels beside controls
TEXT_MUTED = "#8c7961"  # hints, unselected tabs
TEXT_DISABLED = "#b3a185"
ACCENT = "#4a6f86"  # slate blue: selections, slider fill, the current tab
ACCENT_DARK = "#35546a"
ACCENT_TINT = "#e6dfc6"  # a pale wash of the accent: buttons under the pointer
VIEW_BUTTON_INK = "#3f587a"  # dark blue: the Bench and 3D buttons, lettering or (lit) ground
LOCK_TINT = "#f3d9c8"  # background for focus and update notices

# A black box's housing, pale anodised blue: lit, plain, and turning away (core.box_shells).
# Each as (lit, plain, turning away).
SHELL_TINTS = {
    "blue": ("#d8ecfb", "#a6cdee", "#6f9fcb"),
    "silver": ("#f4f3ee", "#d9d8d2", "#a5a59f"),
    "graphite": ("#c9ccd2", "#9499a3", "#666b76"),
}
SHELL_BAND = "#a8584a"  # the dusty red ring of a Thorlabs scan lens

# Ink drawings on the tool palette (raycrafter.gui.tool_icons).
TOOL_INK = "#382719"
TOOL_RAY = "#b44119"
TOOL_BLUE = "#4a7082"
TOOL_GREEN = "#55703c"
TOOL_AXIS = "#74583d"
TOOL_HATCH = "#76684e"
TOOL_GLASS = "#b5bba0"
TOOL_LIGHT = "#faebcb"
TOOL_WOOD = "#d0b38a"
TOOL_BRASS = "#dbb574"
CUBE_FOOTPRINT = "#bfbfbf"  # 25% black: the base of a cage cube, filled lightly and outlined
CUBE_FOOTPRINT_FILL_ALPHA = 0.35  # how much of it the fill shows (0-1)
TOOL_WATER = "#9fbebc"
TOOL_BLADE = "#a49a7e"
TOOL_BLADE_LIGHT = "#d9c69e"
TOOL_SENSOR = "#85aaa2"

# False colour in the SVG chooser's illustrative diffraction image.
PSF_SHADOW = "#151325"
PSF_RING = "#792e71"

# Context-bar medallions and selection.
MEDALLION = "#f6ebd3"  # the disc behind a tool's drawing
TOOL_CHOSEN = "#b3c2c2"  # blue-grey: the chosen tool
TOOL_MARKER = "#2f7fc4"  # bright blue: the mark at the window's edge beside the chosen tool
MEDALLION_RING = "#9a7f55"  # brass-brown ring round it

# The bench and the plots: muted inks, dark enough to read on PAPER.
LENS = "#47718f"  # slate blue
LENS_HOVER = "#2b4a62"  # darker blue for the lens under the pointer
PARAXIAL_ARROW = "#24394a"  # arrowheads of a paraxial lens: LENS at half brightness
ASSEMBLY = "#7a5a8c"  # purple: a lens in an assembly (e.g. a Plossl pair)
ASSEMBLY_HOVER = "#573d66"
GHOST_BLOCKED = "#b53a2d"  # red: a lens being placed where there is no room for it
APERTURE = "#3b2f22"  # a set aperture (iris)
APERTURE_HOVER = "#150f08"
APERTURE_OPEN = "#b3a185"  # an open aperture, which blocks nothing
APERTURE_OPEN_HOVER = "#7d6c55"
OBSTRUCTION = "#2b2b2b"  # near black: an obstruction and its spider vanes (#374)
OBSTRUCTION_HOVER = "#000000"
RAY = "#c98a1b"  # ochre: the rays in the app icon
IMAGE = "#4f7d35"  # green: the image plane and "current image plane" markers
STOP = "#753a6e"  # plum: the tag marking the aperture stop
BACK_APERTURE = "#5c4033"  # brown: the back aperture's tag, and its plane with no size
BACK_APERTURE_HOVER = "#2f201a"
KEY_PLANE = "#b8521c"  # burnt orange: focal points, foci and what is snapped to them
FOCUS_GUIDE_ALPHA = 0.9  # the focus guides (#495): KEY_PLANE, from each focal point
# The teaching overlays (raycrafter.core.overlays).
CHIEF_RAY = "#a83a5e"  # pink-red
MARGINAL_RAY = "#2c6388"  # strong blue
PUPIL = "#237a76"  # teal-cyan: the entrance and exit pupils
CARDINAL = "#58478c"  # violet: focal, principal and nodal points
LENGTH = "#5a4b39"  # dark grey: dimension lines
FADED_RAY_ALPHA = 0.25  # the fields' own rays, while the overlays are shown
# "Colour by height" (#360): the chief ray, then each height out to the rim. The same
# hues as the spherical aberration teaching page's, but with the chief ray red.
HEIGHT_COLOURS = ("#e0301e", "#d99000", "#0a8f5b", "#2a7de1")
HEIGHT_OTHER = "#c9bda6"  # spot points between the coloured rings
GHOST_RAY_ALPHA = 0.55  # rays run on behind the image plane, to the evaluation plane
DETECTOR = "#2a6e70"  # dark teal: the detector's active area
DETECTOR_HOVER = "#123d3f"
DETECTOR_HOUSING = "#9dbcbd"  # pale teal: a named detector's housing (#593), drawn faintly
HOUSING_FILL = "#dfe9e6"  # paler still: its walls, in the drawing of its sizes
MIRROR = "#5c5750"  # warm grey: flat mirrors in 3D, and the power off a mirror
FOLD_MIRROR = "#4d6670"  # cool steel: a fold mirror on the bench
FOLD_MIRROR_HOVER = "#27363d"
FAINT_MIRROR_ALPHA = 0.45  # of a scanning mirror turned to the ends of its scan
WAY_BACK = "#c3cdb4"  # a sage wash behind what the light meets again on its way back (#588)
WAY_BACK_LINE = "#7f7462"  # the dashed outline of a lens met again
SOURCE = "#a2611a"  # brown-orange: the source plane, where the beams are defined
EVALUATION_PLANE = "#3c3f9a"  # indigo: the evaluation plane and the plots worked out there (#245)
TANGENTIAL = "#3f6f96"  # also the through-focus curve
SAGITTAL = "#c4611f"
AIRY = "#8f7d65"  # Airy disk, Airy radius and diffraction limit
TRANSMITTED = "#3f6f96"  # the share of the light transmitted, against field angle
ILLUMINATION = "#c4611f"  # relative illumination, against field angle
# Thin curves of the light lost at each rim or aperture, in the order the light meets them.
LOSS_COLOURS = ["#753a6e", "#2a6e70", "#a2611a", "#a8365a", "#5c4033", "#5a4b39"]
FAINT = "#d6c39c"  # zero lines of the sweep plots, and slider grooves
FOOTPRINT_GRID = "#c1b08c"  # the field of view's chief-ray grid: FAINT 10% darker (Rob 261213)
ZERO_LINE = "#e0d0ac"  # the cross through the middle of the spot diagram
AXIS_LINE = "#b09c7c"  # dashed optical axis in the side view
WARM_CHARCOAL = "#47443f"  # footer values and lower edge of the optical bench
GRID_MINOR = "#f7efdd"  # subdivisions on the bench paper
SIDE_GRID = "#efe3c8"  # faint square grid behind the side view
TIMING = "#b3a185"  # trace/draw timing text
GAP_LINE = "#8f7d65"  # gap dimension lines in the side view
# Immersion media filling a gap (#186), drawn as a translucent wash (MEDIUM_ALPHA, 0 to 255).
MEDIUM_WATER = "#45a6c6"  # sky blue, clearly not the slate blue of glass
MEDIUM_OIL = "#c99a3c"  # amber
MEDIUM_GLYCEROL = "#8fae7a"  # sage
MEDIUM_CUSTOM = "#9c84ad"  # lavender: a medium given by its index and Abbe number
MEDIUM_ALPHA = 60
# The sketch of a tissue phantom in the field panel (raycrafter.gui.phantom_sketch).
TISSUE = "#c9787a"  # dusty rose: the scattering tissue, drawn as a wash
# A phantom's scattered light in the side view and its angles (raycrafter.gui.scattered_light)
SCATTERED_LIGHT = "#c0506a"  # a deeper rose than the tissue, so the band reads on the paper
SCATTERED_ALPHA = 85  # of the band's wash (0 to 255)
SCATTERED_EDGE_ALPHA = 200  # of the band's edge lines
SCATTERED_SAMPLE_ALPHA = 40  # of the sample photons' rays
LEAVING_OBJECTIVE = "#3c3f9a"  # indigo: the angles behind the objective
PHANTOM_TISSUE = "#edd0b7"
PHANTOM_EDGE = "#af896b"
PHANTOM_DOT = "#c89073"
PHANTOM_GLASS = "#c6d5c9"
WARNING_TEXT = "#a8365a"  # what the user should know about a setting, beside it
GAP_EDITABLE = "#2b4a62"  # label of a gap that can be typed
GAP_FIXED = "#8f7d65"  # label of a gap that cannot (e.g. while "Lock focus" sets it)
GAP_LOCKED = "#a8365a"  # label (and its box) of a locked gap
CANVAS_BORDER = "#c3ab80"  # thin frame around each plot

# Colours for telling field angles apart, in the order Zemax uses (blue, green, red, ...),
# dark enough to read on PAPER. After the last one they repeat. All but the grey are near the
# rim of the colour wheel (about 93% saturated), so that beams stand out on the warm paper.
FIELD_COLOURS = [
    "#0b4e9e",  # blue
    "#288009",  # green
    "#b00e0c",  # red
    "#b8860b",  # ochre
    "#630a8c",  # purple
    "#0a8189",  # teal
    "#c4510e",  # orange
    "#ab0c4a",  # rose
    "#6e3208",  # brown
    "#5f5446",  # grey
]


def is_hex_colour(text: str) -> bool:
    """True for a colour written as ``#rrggbb`` (case does not matter), e.g. ``"#3b7dd8"``."""
    return re.fullmatch(r"#[0-9a-fA-F]{6}", text) is not None


# A hue picked by the user is darkened until its relative luminance (0 black, 1 white) is at
# most this, so that yellows, greens and cyans still read on paper.
PICKED_HUE_BRIGHTNESS = 0.85
PICKED_HUE_MAX_LUMINANCE = 0.4


# How good an image is over a scan (``core.scan_map``), worst to best, evenly spaced: matplotlib's
# "cividis", whose lightness rises evenly and which reads the same to colour-blind people.
QUALITY_SCALE = (
    "#00224e", "#1a386f", "#434e6c", "#61656f", "#7d7c78", "#9b9476", "#bcae6c", "#dec958", "#fee838",
)  # fmt: skip


def relative_luminance(colour: str) -> float:
    """How light a ``#rrggbb`` colour looks, from 0 (black) to 1 (white), as WCAG defines it."""
    linear = []
    for start in (1, 3, 5):
        channel = int(colour[start : start + 2], 16) / 255.0
        # sRGB values are gamma encoded; undo that before weighting the channels.
        linear.append(channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4)
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def blended(colour: str, background: str, strength: float) -> str:
    """A hex colour as it looks over a background at an opacity (0 to 1), for what cannot be drawn
    translucent."""
    pairs = [(int(colour[i : i + 2], 16), int(background[i : i + 2], 16)) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(b + strength * (c - b)):02x}" for c, b in pairs)


def hue_colour(hue: float) -> str:
    """A saturated colour of the given hue (0 to 1 round the colour wheel), dark enough to
    read on paper, as a hex string."""
    brightness = PICKED_HUE_BRIGHTNESS
    while True:
        channels = colorsys.hsv_to_rgb(hue % 1.0, 1.0, brightness)
        colour = "#" + "".join(f"{round(255 * channel):02x}" for channel in channels)
        if relative_luminance(colour) <= PICKED_HUE_MAX_LUMINANCE:
            return colour
        brightness -= 0.01


# One colour for each design on a page that compares designs (up to six, then they repeat): slate
# blue, burnt orange, green, purple, wine and teal, which the report's curves and the app share.
DESIGN_COLOURS = ["#3f6f96", "#c4611f", "#4f7d35", "#7a5a8c", "#a83a5e", "#237a76"]


def design_colour(design_number: int) -> str:
    """The colour of the design with this (zero-based) number in a comparison."""
    return DESIGN_COLOURS[design_number % len(DESIGN_COLOURS)]


def field_colour(field_number: int) -> str:
    """The colour of the field with this (zero-based) number when fields are told apart."""
    return FIELD_COLOURS[field_number % len(FIELD_COLOURS)]


# Beam colours from wavelength are darkened to this fraction of full brightness, so that
# yellow and green beams still stand out against the pale background.
BEAM_COLOUR_BRIGHTNESS = 0.8

# Spectral colour stops, (wavelength in nm, (red, green, blue) from 0 to 1), after the
# widely used approximation by Dan Bruton. Colours are interpolated linearly between stops;
# wavelengths outside the visible range take the colour of the nearest end.
_SPECTRUM_STOPS = [
    (380.0, (0.5, 0.0, 1.0)),  # violet
    (440.0, (0.0, 0.0, 1.0)),  # blue
    (490.0, (0.0, 1.0, 1.0)),  # cyan
    (510.0, (0.0, 1.0, 0.0)),  # green
    (580.0, (1.0, 1.0, 0.0)),  # yellow
    (645.0, (1.0, 0.0, 0.0)),  # red
    (780.0, (0.5, 0.0, 0.0)),  # deep red, used for the near infrared too
]


def curve_colours(wavelengths_nm: list[float]) -> list[str]:
    """A colour for each of several wavelengths' curves: that of the wavelength, unless two
    would look alike (e.g. two infrared lines, both deep red); then the field colours."""
    colours = [wavelength_colour(wavelength) for wavelength in wavelengths_nm]
    if len(set(colours)) < len(colours):
        return [field_colour(number) for number in range(len(colours))]
    return colours


def spectral_rgb(wavelength_nm: float) -> tuple[float, float, float]:
    """The approximate colour of light of this wavelength at full brightness: red, green and
    blue from 0 to 1, interpolated between ``_SPECTRUM_STOPS``."""
    stop_wavelengths = [stop_wavelength for stop_wavelength, _rgb in _SPECTRUM_STOPS]
    red, green, blue = (
        # np.interp holds the end values beyond either end of the spectrum.
        float(
            np.interp(
                wavelength_nm, stop_wavelengths, [rgb[channel] for _w, rgb in _SPECTRUM_STOPS]
            )
        )
        for channel in range(3)
    )
    return red, green, blue


def wavelength_colour(wavelength_nm: float) -> str:
    """An approximate colour for light of the given wavelength, as a hex string.

    Parameters
    ----------
    wavelength_nm : float
        Wavelength in nanometres.

    Returns
    -------
    str
        A colour such as ``"#83cc00"`` (for 555 nm), darkened by BEAM_COLOUR_BRIGHTNESS.
    """
    red, green, blue = (
        round(255 * BEAM_COLOUR_BRIGHTNESS * value) for value in spectral_rgb(wavelength_nm)
    )
    return f"#{red:02x}{green:02x}{blue:02x}"
