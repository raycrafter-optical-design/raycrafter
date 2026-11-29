"""Colours shared by the GUI and the HTML report, so both look like the same instrument.

Plain hex strings, with no Qt or matplotlib dependency.
"""

import colorsys
import re

import numpy as np

LENS = "#3b7dd8"  # blue
LENS_HOVER = "#1c4f9c"  # darker blue for the lens under the pointer
PARAXIAL_ARROW = "#1d3e6c"  # arrowheads of a paraxial lens: LENS at half brightness
ASSEMBLY = "#7048e8"  # purple: a lens in an assembly (e.g. a Plossl pair)
ASSEMBLY_HOVER = "#4c2fb0"
GHOST_BLOCKED = "#e03131"  # red: a lens being placed where there is no room for it
APERTURE = "#343a40"  # a set aperture (iris)
APERTURE_HOVER = "#000000"
APERTURE_OPEN = "#adb5bd"  # an open aperture, which blocks nothing
APERTURE_OPEN_HOVER = "#6c757d"
RAY = "#e8a317"  # amber: the rays in the app icon
IMAGE = "#2f9e44"  # green: the image plane and "current image plane" markers
STOP = "#862e9c"  # plum: the tag marking the aperture stop
BACK_APERTURE = "#5c4033"  # brown: the tag marking the back aperture
KEY_PLANE = "#d9480f"  # burnt orange: focal points, foci and what is snapped to them
# The teaching overlays (raycrafter.core.overlays).
CHIEF_RAY = "#d6336c"  # pink-red
MARGINAL_RAY = "#1971c2"  # strong blue
PUPIL = "#0c8599"  # teal-cyan: the entrance and exit pupils
CARDINAL = "#5f3dc4"  # violet: focal, principal and nodal points
LENGTH = "#495057"  # dark grey: dimension lines
FADED_RAY_ALPHA = 0.25  # the fields' own rays, while the overlays are shown
MOUNT = "#8d939a"  # grey: mechanical mounts
MOUNT_SELECTED = "#495057"  # darker grey: the mount selected or under the pointer
DETECTOR = "#0b7285"  # dark teal: the detector's active area
DETECTOR_HOVER = "#063f4a"
SOURCE = "#b5650d"  # brown-orange: the source plane, where the beams are defined
TANGENTIAL = "#3b7dd8"  # also the through-focus curve
SAGITTAL = "#e8590c"
AIRY = "#868e96"  # Airy disk, Airy radius and diffraction limit
TEXT = "#343a40"
TRANSMITTED = "#3b7dd8"  # the share of the light transmitted, against field angle
ILLUMINATION = "#e8590c"  # relative illumination, against field angle
# Thin curves of the light lost at each rim or mount, in the order the light meets them.
LOSS_COLOURS = ["#862e9c", "#0b7285", "#b5650d", "#c2255c", "#5c4033", "#495057"]
FAINT = "#ced4da"  # zero lines and borders
AXIS_LINE = "#adb5bd"  # dashed optical axis in the side view
SIDE_GRID = "#e9ecef"  # faint square grid behind the side view
TIMING = "#adb5bd"  # trace/draw timing text
GAP_LINE = "#868e96"  # gap dimension lines in the side view
GAP_EDITABLE = "#1c4f9c"  # label of a gap that can be typed
GAP_FIXED = "#868e96"  # label of a gap that cannot (e.g. while "Lock focus" sets it)
GAP_LOCKED = "#c2255c"  # label (and its box) of a locked gap
CANVAS_BORDER = "#adb5bd"  # thin frame around each plot

# Colours for telling field angles apart, in the order Zemax uses (blue, green, red, ...),
# dark enough to read on white. After the last one they repeat.
FIELD_COLOURS = [
    "#1c62d6",  # blue
    "#2b9a3e",  # green
    "#d62728",  # red
    "#d9a400",  # yellow
    "#8e44c9",  # purple
    "#0f9fb0",  # cyan
    "#e8590c",  # orange
    "#c2255c",  # pink
    "#5c3d2e",  # brown
    "#495057",  # grey
]


def is_hex_colour(text: str) -> bool:
    """True for a colour written as ``#rrggbb`` (case does not matter), e.g. ``"#3b7dd8"``."""
    return re.fullmatch(r"#[0-9a-fA-F]{6}", text) is not None


# A hue picked by the user is darkened until its relative luminance (0 black, 1 white) is at
# most this, so that yellows, greens and cyans still read on white.
PICKED_HUE_BRIGHTNESS = 0.85
PICKED_HUE_MAX_LUMINANCE = 0.4


def relative_luminance(colour: str) -> float:
    """How light a ``#rrggbb`` colour looks, from 0 (black) to 1 (white), as WCAG defines it."""
    linear = []
    for start in (1, 3, 5):
        channel = int(colour[start : start + 2], 16) / 255.0
        # sRGB values are gamma encoded; undo that before weighting the channels.
        linear.append(channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4)
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def hue_colour(hue: float) -> str:
    """A saturated colour of the given hue (0 to 1 round the colour wheel), dark enough to
    read on white, as a hex string."""
    brightness = PICKED_HUE_BRIGHTNESS
    while True:
        channels = colorsys.hsv_to_rgb(hue % 1.0, 1.0, brightness)
        colour = "#" + "".join(f"{round(255 * channel):02x}" for channel in channels)
        if relative_luminance(colour) <= PICKED_HUE_MAX_LUMINANCE:
            return colour
        brightness -= 0.01


def field_colour(field_number: int) -> str:
    """The colour of the field with this (zero-based) number when fields are told apart."""
    return FIELD_COLOURS[field_number % len(FIELD_COLOURS)]


# Beam colours from wavelength are darkened to this fraction of full brightness, so that
# yellow and green beams still stand out against the white background.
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
    stop_wavelengths = [stop_wavelength for stop_wavelength, _rgb in _SPECTRUM_STOPS]
    channels = []
    for channel in range(3):  # red, green, blue
        channel_values = [stop_rgb[channel] for _wavelength, stop_rgb in _SPECTRUM_STOPS]
        # np.interp holds the end values beyond either end of the spectrum.
        value = float(np.interp(wavelength_nm, stop_wavelengths, channel_values))
        channels.append(round(255 * BEAM_COLOUR_BRIGHTNESS * value))
    red, green, blue = channels
    return f"#{red:02x}{green:02x}{blue:02x}"
