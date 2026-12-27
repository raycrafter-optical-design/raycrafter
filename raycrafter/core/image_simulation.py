"""A picture as the design images it (#125): blur, distortion, colour and shading at once.

The picture is a flat scene in front of the first lens: for a finite object it lies on the
source plane and has a width in mm; for beams (a scene at infinity) it is a flat chart far
away, with a width in degrees, whose points are in proportion to the tangents of their angles,
so a camera lens without distortion shows it undistorted. It is lit evenly, and the selected
field says how: the width, NA or filled stop of its light (its own place, and a beam's offset,
are not used).

The design is rotationally symmetric, so only points along one radius of the picture are
traced, at one wavelength for each colour channel; every other point follows by rotation. An
obstruction with vanes, off the axis or not round is an exception, and so are the tilted outline
of a fold mirror and the edges of a rectangular lens, window or aperture (#23) that cut some of
the light: the rays are traced past them, and what they stop is worked out for each ray after
the rotation (``image_shadows``, #392). What moves the light itself to one side, a plate tilted
in converging light or an off-axis parabola, has no picture (``ONE_SIDED_REASON``): turned round
the axis, the shift would open the middle of the picture into a ring.
Then the light is added up on the image plane:

- The picture is divided into small cells, each with its colour. Each cell sends rays from
  places spread evenly over the pupil, each ray from its own spot within the cell, so that
  the cell's whole area is imaged. **The places in the pupil do not turn with the cell**:
  if they did, their pattern would show as rings and swirls about the axis far from focus.
- So each radius is traced from a fine polar grid of pupil places, and a ray of a cell at
  some angle round the axis takes the grid's place that much turned back. Where it lands is
  interpolated between the grid's rings and spokes around that place and between the two
  traced radii either side of its start, then rotated. Rays that are blocked carry
  nothing, so vignetting shows.
- Each ray is also weighted by how much light the scene sends into the system from there
  (``vignetting.light_from_scene``), for the aperture the scene's light fills: the filled
  stop, else the field's own beam; and for a distant scene by the cube of the cosine of the
  angle, for the flat chart's even brightness. So the image dims towards its edge (cos^4 for
  a thin lens at the stop), and further where the field's own rays are blocked.
- Where the field is wider than the aperture already on the axis, it is imaged with the
  aperture filled instead: the aperture's own dimming off the axis is then counted once, not
  both in that weight and in the rays it blocks. Only a round aperture can be filled so: a
  rectangle narrower than the field cuts it as it is.
- A distant scene sends parallel light, whatever the field's vergence. Its beams pivot where
  the design's own beams do (#582): at the stop they fill, else where the field's beam pivots
  (``BeamField.pivot_z_mm``), else on the source plane. That is the design's entrance pupil,
  and where the exported Zemax file pivots its beams too (``zmx_export.file_pivot_z_mm``,
  where every beam pivots in one place). Swung about the first lens instead, they walked off
  the pupil a relay images onto a later lens, and were clipped there. So where the source
  plane is matters, unless a stop is filled.

While the evaluation plane is separate (#249) the picture is imaged there, as the plane's other
analyses are (``evaluation_plane.evaluated_state``): the light is added up on that plane, behind
the lenses in front of it only, and the result says so (``evaluation_plane``). A stop behind
the plane still sets the pupil.

A picture's values are those of an ordinary image file (sRGB): they are turned into light,
which is what adds up, and ``ImageSimulationResult.image`` is light too, 1 being that of a
white picture next to the axis (``shown`` turns it back for display). It is **geometric**:
there is no diffraction, so a very good system looks perfect, and losses in glass and at
surfaces are not included. An output that is collimated makes no image.

The work is in two steps, so that a window can do the slow one beside its other work:
``prepare_image_simulation`` traces the rays, and ``render_image`` adds up the light (arrays
only: it touches neither the design nor Optiland).

It has no Qt code.
"""

from __future__ import annotations

import contextlib
import copy
from collections.abc import Callable, Collection
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from matplotlib.image import imread
from optiland.optic import Optic
from PIL import Image
from scipy.ndimage import map_coordinates

from raycrafter.core import obstructions, scanners
from raycrafter.core.analysis import trace_spot, transmitted
from raycrafter.core.back_aperture import clear_rectangle_half_sides_mm
from raycrafter.core.cylinders import cylinder_reason
from raycrafter.core.detector import pupil_points
from raycrafter.core.evaluation_plane import evaluated_state, evaluation_plane_text
from raycrafter.core.field_sweep import default_max_angle_deg, why_no_sweep
from raycrafter.core.fields import (
    chief_ray_angle_deg,
    field_height_mm,
    source_to_lens_mm,
    swung_to_angle,
)
from raycrafter.core.fold_path import image_orientation_text
from raycrafter.core.glass_path import formula_range_notes
from raycrafter.core.image_shadows import Shadow, open_share_of_all, shadows_recorded
from raycrafter.core.light_guide import light_guide_reason
from raycrafter.core.optic_apertures import obstructions_seen_through, rectangles_seen_through
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.plate_tilt import has_tilted_mirror, tilted_plates
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields_reporting,
    trace_rays,
)
from raycrafter.core.state import (
    AnyField,
    BeamField,
    BeamProfile,
    EvaluatedState,
    OpticalState,
    PlacedCubeSection,
    PlacedMirror,
    PlacedObstruction,
    VignettingFactors,
    is_fold_mirror,
    is_plain_fold,
)
from raycrafter.core.stop import (
    fill_stop_at,
    filled_stop,
    stop_holder,
    stop_index,
    with_stop_filled,
)
from raycrafter.core.vignetting import light_from_scene
from raycrafter.core.wavefront import SWEEP_PUPIL_SAMPLES, trace_wavefronts

# The C, d and F lines of hydrogen and helium: the usual red, green and blue of lens design.
WHITE_WAVELENGTHS_NM = (656.3, 587.6, 486.1)
VISIBLE_RANGE_NM = (400.0, 700.0)
DEFAULT_PIXELS = 400  # across the rendered image
PIXEL_RANGE = (50, 1200)
MAX_BEAM_WIDTH_DEG = 150.0
MAX_DEFAULT_ANGLE_DEG = 60.0  # of the default picture's corners
RADII = 65  # traced points from the middle of the picture to just beyond its corners
RADII_MARGIN = 1.05
PROBE_RAYS = 100  # at each, to size the image and the blur
MIRROR_PROBE_AZIMUTHS = 16  # directions round the axis in which a fold mirror's clipping is sought
# The furthest a central ray, turned back round the axis, may land from where the one in y does,
# as a share of the image's width.
MOST_ONE_SIDED_SHARE = 0.01
# The most the share of the light that gets through may differ round the axis where a tilted return
# mirror (#588) puts the light off the middle of the lenses it meets again.
MOST_ONE_SIDED_LOSS = 0.05
# The polar grid of pupil places traced at each radius, from which the rays are taken.
PUPIL_RINGS = 24  # from the centre of the pupil to its rim
PUPIL_SPOKES = 128  # round the pupil
FEWEST_RAYS = 100  # from each cell ...
MOST_RAYS = 400  # ... and as many as this where the blur is wide
RAYS_PER_BLUR_PIXEL = 0.3  # rays per pixel of the square of the blur's diameter
LATTICE_RANGE = (0.25, 2.0)  # cells across the picture, in image widths in pixels
DEPOSITS_AT_ONCE = 1_000_000  # rays added up between reports of progress
CHESSBOARD_SQUARES = 8
CHESSBOARD_PIXELS = 512
# Photographs that come with RayCrafter, to choose instead of the chessboard, by name.
PICTURES_FOLDER = Path(__file__).parent / "pictures"
BUILT_IN_PICTURES = {
    "Swiss Alps": PICTURES_FOLDER / "swiss_alps.jpg",
    "London dog days": PICTURES_FOLDER / "london_dog_days.jpg",
}
LUMINANCE = np.array([0.2126, 0.7152, 0.0722])  # of red, green and blue, for one wavelength
# A larger picture is shrunk to this on its longer side: no image has more cells across.
LARGEST_PICTURE_SIDE = 2 * PIXEL_RANGE[1]
MOST_TALL = 8  # the picture's height over its width, at most
NO_LIGHT_IN_THE_MIDDLE = "No light reaches the image plane from the middle of the picture"
ONE_SIDED_REASON = (
    "Not for this design: a tilted plate, a tilted mirror or an off-axis mirror moves the light to "
    "one side, and the picture is worked out as if the design were the same all round its axis"
)
EXIF_ORIENTATION = 274  # the tag by which a camera says which way up a photograph is


@dataclass
class ImageSimulationResult:
    """A picture and its image on the image plane.

    ``source`` and ``image`` have shape (rows, columns, 3), the first row at the top (+y)
    and the first column at the left (-x). An image that lands upside down, as that of a
    single lens does, is turned upright (``turned_upright``): the picture and its image then
    look the same way up, and its first row is at -y and its first column at +x. With nothing
    to show ``image`` is empty and ``unavailable_reason`` says why.
    """

    # The picture, as in its file (sRGB, 0 to 1); grey if there is one wavelength.
    source: np.ndarray = field(default_factory=lambda: np.empty((0, 0, 3)))
    # The light on the image plane: 1 is that of a white picture next to the axis.
    image: np.ndarray = field(default_factory=lambda: np.empty((0, 0, 3)))
    width: float = float("nan")  # of the picture, in ``width_unit``
    width_unit: str = "deg"  # "deg" for a distant scene, "mm" on a finite object
    height: float = float("nan")  # of the picture, in the same unit
    half_width_mm: float = float("nan")  # of the frame of ``image`` on the image plane
    half_height_mm: float = float("nan")
    wavelengths_nm: tuple[float, ...] = ()  # red, green, blue; or a single one, shown grey
    rays_per_cell: int = 0
    notes: list[str] = field(default_factory=list)
    # Said where the picture is shown, if the folds make the real image a mirror image of it.
    image_orientation: str = ""
    # "at the evaluation plane, z = .. mm" while the image is there, not at the image plane.
    evaluation_plane: str = ""
    # The image landed upside down, and ``image`` is turned half a turn, so that it stands as
    # the picture does: its first row is then at -y and its first column at +x.
    turned_upright: bool = False
    unavailable_reason: str = ""
    # The RMS spot radius of the selected field, as the status bar gives it; None if no ray
    # arrives or there is no image.
    rms_spot_radius_um: float | None = None
    # The largest RMS spot radius anywhere in the picture, its colours together.
    widest_rms_spot_um: float | None = None

    @property
    def shown(self) -> np.ndarray:
        """The image as a screen shows it (sRGB, 0 to 1); brighter than white is white."""
        return to_srgb(self.image)

    @property
    def shown_source(self) -> np.ndarray:
        """The picture as it is shown beside the image: its light averaged over as many pixels
        across as the image has (sRGB, 0 to 1), so that the two are compared alike. A picture
        with fewer pixels, or with no image beside it, is shown as it is."""
        rows, columns = self.source.shape[:2]
        across = self.image.shape[1] if self.image.size else 0
        if not 0 < across < columns:
            return self.source
        down = max(1, int(round(rows * across / columns)))
        # However much finer the picture is, every pixel of it counts.
        points = int(np.ceil(columns / across))
        return to_srgb(_in_cells(to_light(self.source), down, across, most_points=points))

    @property
    def pixel_um(self) -> float | None:
        """The side of one pixel of ``image`` on the image plane; None with no image."""
        if not self.image.size:
            return None
        return 2000.0 * self.half_width_mm / self.image.shape[1]

    @property
    def spots_smaller_than_pixel(self) -> bool | None:
        """True if the lens's blur cannot be seen anywhere in the image: the RMS spot radius is
        smaller than a pixel for the selected field and at every place in the picture, its
        colours together (an axis field alone would say nothing of blurred corners). None if
        that is not known."""
        if self.rms_spot_radius_um is None or self.widest_rms_spot_um is None:
            return None
        if self.pixel_um is None:
            return None
        return bool(max(self.rms_spot_radius_um, self.widest_rms_spot_um) < self.pixel_um)

    def image_title(self, before_wavelengths: str = " ") -> str:
        """The image's size on the image plane, its pixel's and the wavelengths; a figure with
        little room gives a new line as ``before_wavelengths``."""
        pixel = self.pixel_um
        assert pixel is not None
        size = f"{2 * self.half_width_mm:.3g} x {2 * self.half_height_mm:.3g} mm"
        pixel_text = (
            f"{pixel:.2g}" if pixel < 1 else f"{pixel:.1f}" if pixel < 10 else f"{pixel:.0f}"
        )
        wavelengths = ", ".join(f"{value:g}" for value in self.wavelengths_nm)
        return f"Image: {size}, pixels of {pixel_text} µm{before_wavelengths}at {wavelengths} nm"


@dataclass
class _Traced:
    """Where the rays from each traced radius land: one for each of a set of pupil places."""

    # Each of shape (channels, radii, rays):
    arrived: np.ndarray  # 1 for a ray that gets through, else 0
    x_mm: np.ndarray  # on the image plane; 0 for a ray that does not get through
    y_mm: np.ndarray
    # The obstructions and fold mirrors the rays were traced past (``image_shadows``).
    shadows: list[Shadow] = field(default_factory=list)


@dataclass
class ImagePlan:
    """Everything ``render_image`` needs: the traced rays and the picture in cells."""

    result: ImageSimulationResult  # with an empty image
    cells: np.ndarray = field(default_factory=lambda: np.empty((0, 0, 0)))  # rows, columns, channel
    cell_size: tuple[float, float] = (0.0, 0.0)  # x, y, in object units
    radius_step: float = 0.0  # between traced radii, in object units
    traced: _Traced | None = None  # from the polar pupil grid, ring by ring
    illumination: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))  # channels, radii
    shape: tuple[int, int] = (0, 0)  # of the image: rows, columns
    pixel_mm: float = 0.0
    scale: float = 0.0  # from the light added up in a pixel to brightness


# ----------------------------------------------------------------------------- pictures


def chessboard(squares: int = CHESSBOARD_SQUARES, pixels: int = CHESSBOARD_PIXELS) -> np.ndarray:
    """A black and white chessboard, shape (pixels, pixels, 3), values 0 or 1."""
    square = np.arange(pixels) * squares // pixels
    board = ((square[:, None] + square[None, :]) % 2 == 0).astype(float)
    return np.repeat(board[:, :, None], 3, axis=2)


def load_picture(path: str | Path) -> np.ndarray:
    """An image file (PNG, JPEG, TIFF, ...) as an array (rows, columns, 3) of 0 to 1.

    ``path`` may also be the name of a built-in picture (``BUILT_IN_PICTURES``).

    Raises
    ------
    ValueError
        If the file cannot be read as a picture.
    """
    path = BUILT_IN_PICTURES.get(str(path), path)
    try:
        with Image.open(path) as opened:
            # Pillow turns a TIFF the right way up itself as it reads it.
            turned_when_read = opened.format == "TIFF"
            orientation = 1 if turned_when_read else opened.getexif().get(EXIF_ORIENTATION, 1)
        return as_picture(_upright(imread(path), orientation))
    except (OSError, SyntaxError) as error:  # Pillow raises SyntaxError for a broken file
        raise ValueError(f"Cannot read the picture {path}: {error}") from error


def _upright(values: np.ndarray, orientation: int) -> np.ndarray:
    """A photograph's pixels turned the way up its EXIF orientation (1 to 8) says."""
    if orientation in (5, 6, 7, 8):  # stored on its side
        values = np.swapaxes(values, 0, 1)
    if orientation in (2, 3, 6, 7):  # left and right changed over
        values = values[:, ::-1]
    if orientation in (3, 4, 7, 8):  # top and bottom changed over
        values = values[::-1]
    return values


def as_picture(values: np.ndarray) -> np.ndarray:
    """A grey, colour or see-through picture as an array (rows, columns, 3) of 0 to 1.

    Whole numbers are taken as 0 to the largest their type holds; see-through parts are put
    on white. A picture larger than LARGEST_PICTURE_SIDE is shrunk by averaging blocks of
    pixels.

    Raises
    ------
    ValueError
        If the array is not a picture.
    """
    values = np.asarray(values)
    largest = np.iinfo(values.dtype).max if np.issubdtype(values.dtype, np.integer) else 1
    if values.ndim == 2:
        values = values[:, :, None]
    if values.ndim != 3 or values.shape[2] not in (1, 2, 3, 4) or min(values.shape[:2]) < 2:
        raise ValueError("A picture is an array of rows x columns, of grey or colour values")
    block = -(-max(values.shape[:2]) // LARGEST_PICTURE_SIDE)  # rounded up
    if block > 1 and min(values.shape[:2]) >= 2 * block:
        rows, columns = (side // block for side in values.shape[:2])
        trimmed = values[: rows * block, : columns * block]
        values = trimmed.reshape(rows, block, columns, block, -1).mean(axis=(1, 3))
    values = np.asarray(values, dtype=float) / largest
    if values.shape[2] in (2, 4):  # the last is how opaque each point is
        opacity = values[:, :, -1:]
        values = values[:, :, :-1] * opacity + (1.0 - opacity)
    if values.shape[2] == 1:
        values = np.repeat(values, 3, axis=2)
    return np.clip(np.nan_to_num(values), 0.0, 1.0)


def to_light(srgb: np.ndarray) -> np.ndarray:
    """The light (0 to 1) behind the values of an ordinary image file (sRGB)."""
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def to_srgb(light: np.ndarray) -> np.ndarray:
    """The sRGB values (0 to 1) that show this much light; more than 1 shows as 1."""
    light = np.clip(light, 0.0, 1.0)
    return np.where(light <= 0.0031308, 12.92 * light, 1.055 * light ** (1.0 / 2.4) - 0.055)


# ----------------------------------------------------------------------------- settings


def default_wavelengths_nm(state: OpticalState) -> tuple[float, ...]:
    """White light (``WHITE_WAVELENGTHS_NM``) if all the design's wavelengths are visible,
    else the design's own (``design_wavelengths_nm``)."""
    low, high = VISIBLE_RANGE_NM
    if all(low <= light.wavelength_nm <= high for light in state.fields):
        return WHITE_WAVELENGTHS_NM
    return design_wavelengths_nm(state)


def design_wavelengths_nm(state: OpticalState) -> tuple[float, ...]:
    """The design's wavelengths for red, green and blue: its longest, one in between and its
    shortest. With one wavelength only, just that one, to be shown in grey."""
    wavelengths = sorted({light.wavelength_nm for light in state.fields})
    if len(wavelengths) == 1:
        return (wavelengths[0],)
    shortest, longest = wavelengths[0], wavelengths[-1]
    halfway = 0.5 * (shortest + longest)
    between = wavelengths[1:-1]
    middle = min(between, key=lambda value: abs(value - halfway)) if between else halfway
    return (longest, middle, shortest)


def default_picture_width(state: OpticalState, aspect: float = 1.0) -> float:
    """The width (degrees, or mm on a finite object) that puts the picture's corners at the
    design's farthest field, or at 10 degrees if all its fields are on the axis.

    ``aspect`` is the picture's height over its width.
    """
    diagonal = float(np.hypot(1.0, aspect))
    if state.has_finite_object:
        corner_mm = max(field_height_mm(light) for light in state.fields)
        if corner_mm == 0.0:
            corner_mm = source_to_lens_mm(state) * float(np.tan(np.radians(10.0)))
        width = 2.0 * corner_mm / diagonal
    else:
        corner = min(default_max_angle_deg(state), MAX_DEFAULT_ANGLE_DEG)
        width = 2.0 * float(np.degrees(np.arctan(np.tan(np.radians(corner)) / diagonal)))
    return float(f"{width:.3g}")


# ----------------------------------------------------------------------------- tracing


def compute_image_simulation(
    state: OpticalState,
    picture: np.ndarray | None = None,
    width: float | None = None,
    wavelengths_nm: tuple[float, ...] | None = None,
    pixels: int = DEFAULT_PIXELS,
) -> ImageSimulationResult:
    """The picture as the design images it, on the current image plane, or the evaluation plane
    (see the module docstring). It takes a few seconds.

    Parameters
    ----------
    state : OpticalState
        The bench.
    picture : numpy.ndarray, optional
        Rows x columns, grey or colour (``as_picture``); a chessboard if left out.
    width : float, optional
        Of the picture: in degrees for beams, in mm for object points. The default is
        ``default_picture_width``.
    wavelengths_nm : tuple of float, optional
        For red, green and blue, or one wavelength shown in grey. The default is
        ``default_wavelengths_nm``.
    pixels : int
        Across the rendered image; for a picture taller than wide, about this many down it.

    Raises
    ------
    ValueError
        If the picture, width, wavelengths or number of pixels is no good.
    """
    rendered = render_image(prepare_image_simulation(state, picture, width, wavelengths_nm, pixels))
    assert rendered is not None  # nothing asked it to stop
    return rendered


def prepare_image_simulation(
    state: OpticalState,
    picture: np.ndarray | None = None,
    width: float | None = None,
    wavelengths_nm: tuple[float, ...] | None = None,
    pixels: int = DEFAULT_PIXELS,
) -> ImagePlan:
    """Trace the rays of an image simulation; ``render_image`` then makes the image.

    The arguments and errors are those of ``compute_image_simulation``. The picture is imaged at
    the evaluation plane while it is separate from the image plane.
    """
    state = evaluated_state(state)
    picture = chessboard() if picture is None else as_picture(picture)
    aspect = picture.shape[0] / picture.shape[1]
    wavelengths = _checked_wavelengths(state, wavelengths_nm)
    if not PIXEL_RANGE[0] <= pixels <= PIXEL_RANGE[1]:
        raise ValueError(f"The image must be {PIXEL_RANGE[0]} to {PIXEL_RANGE[1]} pixels across")
    if aspect > MOST_TALL:
        raise ValueError(f"The picture may be at most {MOST_TALL} times as tall as it is wide")
    if aspect > 1.0:  # the number of pixels bounds the longer side
        pixels = max(PIXEL_RANGE[0], int(round(pixels / aspect)))
    finite = state.has_finite_object
    reason = (
        light_guide_reason(state, "image_simulation")
        # It traces one radius of the picture and turns it: a cylinder is not round (#400).
        or cylinder_reason(state, "image_simulation")
        # Its scene is a field of beam angles in front of the lenses, not a scan (#375).
        or (scanners.IMAGE_SIMULATION_REASON if scanners.has_scanners(state) else "")
        or (why_no_sweep(state) if state.focusing_elements else "No lens on the bench")
    )
    if width is None:
        width = float("nan") if reason else default_picture_width(state, aspect)
    elif not (width > 0.0 and (finite or width <= MAX_BEAM_WIDTH_DEG)):
        limit = "" if finite else f" and at most {MAX_BEAM_WIDTH_DEG:g} degrees"
        raise ValueError(f"The picture's width must be above 0{limit}, not {width!r}")

    grey = len(wavelengths) == 1
    light = to_light(picture)
    if grey:
        light = np.repeat((light @ LUMINANCE)[:, :, None], 3, axis=2)
        picture = to_srgb(light)
    result = ImageSimulationResult(
        source=picture,
        width=float(width),
        width_unit="mm" if finite else "deg",
        wavelengths_nm=wavelengths,
        evaluation_plane=evaluation_plane_text(state),
    )
    if reason:
        return ImagePlan(replace(result, unavailable_reason=reason))

    lit, notes = scene_lighting(state)
    result.notes = notes + formula_range_notes(state, list(wavelengths))
    result.image_orientation = image_orientation_text(state)
    if _output_is_collimated(lit):
        reason = (
            "The output is collimated, so there is no image: add a lens (for a telescope, a "
            "paraxial lens as the eye)"
        )
        return ImagePlan(replace(result, unavailable_reason=reason))

    # The picture's half sizes in object units: mm, or for a distant scene tangents.
    half_x = 0.5 * width if finite else float(np.tan(np.radians(0.5 * width)))
    half_y = half_x * aspect
    result.height = 2.0 * half_y if finite else 2.0 * float(np.degrees(np.arctan(half_y)))
    radii = np.linspace(0.0, RADII_MARGIN * np.hypot(half_x, half_y), RADII)
    distance = source_to_lens_mm(state) if finite else 1.0
    angles_deg = -np.degrees(np.arctan(radii / distance))
    optic = build_optic(lit)

    # What is not the same all round the axis is seen past here, and stops its light afterwards.
    mirrors_cut = _mirrors_cut_light(lit, angles_deg, wavelengths[len(wavelengths) // 2])
    past: set[str] = set() if obstructions.all_round_about_axis(lit) else {"obstructions"}
    if mirrors_cut:
        past |= {"obstructions", "mirrors"}
    if _rectangles_cut_light(lit, angles_deg, wavelengths[len(wavelengths) // 2]):
        past.add("rectangles")
    probe = _trace_radii(lit, optic, angles_deg, wavelengths, pupil_points(PROBE_RAYS), past)
    frame = _frame(probe, radii, half_x, half_y, pixels)
    if isinstance(frame, str):
        return ImagePlan(replace(result, unavailable_reason=frame))
    # The middle, half way out and the corners, in every direction round the axis.
    some_angles_deg = angles_deg[[0, RADII // 2, -1]]
    one_sided_mm = _one_sided_shift_mm(lit, some_angles_deg, wavelengths[len(wavelengths) // 2])
    if (
        one_sided_mm > MOST_ONE_SIDED_SHARE * frame.columns * frame.pixel_mm
        or _one_sided_loss(lit, some_angles_deg, wavelengths[len(wavelengths) // 2])
        > MOST_ONE_SIDED_LOSS
    ):
        return ImagePlan(replace(result, unavailable_reason=ONE_SIDED_REASON))
    rays = int(np.clip(RAYS_PER_BLUR_PIXEL * frame.blur_pixels**2, FEWEST_RAYS, MOST_RAYS))
    traced = _trace_radii(lit, optic, angles_deg, wavelengths, _pupil_grid(), past)

    # Cells no bigger than a pixel's worth of picture where the magnification is largest.
    columns = int(
        np.clip(
            np.ceil(2.0 * half_x * frame.largest_magnification / frame.pixel_mm),
            LATTICE_RANGE[0] * pixels,
            LATTICE_RANGE[1] * pixels,
        )
    )
    rows = max(1, int(round(columns * aspect)))
    cell_size = (2.0 * half_x / columns, 2.0 * half_y / rows)
    cells = _in_cells(light, rows, columns)
    if grey:
        cells = cells[:, :, :1]

    illumination = _illumination(lit, angles_deg, wavelengths)
    # What a white picture gives a pixel next to the axis: the share of the rays that get
    # through, looked up as ``render_image`` does, times the number of cells imaged into it.
    middle = len(wavelengths) // 2
    through_on_axis = _share_through(traced, middle, rays)
    if not through_on_axis > 0.0:  # an obstruction covers the beam, or a mirror misses it
        return ImagePlan(replace(result, unavailable_reason=NO_LIGHT_IN_THE_MIDDLE))
    cells_per_pixel = (frame.pixel_mm / frame.magnification) ** 2 / (cell_size[0] * cell_size[1])
    result.turned_upright = frame.inverted
    result.half_width_mm = 0.5 * frame.columns * frame.pixel_mm
    result.half_height_mm = 0.5 * frame.rows * frame.pixel_mm
    result.rays_per_cell = rays
    corner = float(np.hypot(half_x, half_y))
    result.widest_rms_spot_um = 1000.0 * _widest_rms_mm(probe, radii, corner)
    spot = trace_spot(state)  # of the selected field as it is, not as the scene lights it
    if spot.has_light:
        result.rms_spot_radius_um = float(spot.rms_radius) * 1000.0
    return ImagePlan(
        result,
        cells=cells,
        cell_size=cell_size,
        radius_step=float(radii[1]),
        traced=traced,
        illumination=illumination,
        shape=(frame.rows, frame.columns),
        pixel_mm=frame.pixel_mm,
        scale=1.0 / (through_on_axis * cells_per_pixel),
    )


def _checked_wavelengths(
    state: OpticalState, wavelengths_nm: tuple[float, ...] | None
) -> tuple[float, ...]:
    if wavelengths_nm is None:
        return default_wavelengths_nm(state)
    wavelengths = tuple(float(value) for value in wavelengths_nm)
    if len(wavelengths) not in (1, 3) or not all(value > 0.0 for value in wavelengths):
        raise ValueError("Give three wavelengths (red, green, blue) in nm, or one")
    return wavelengths


def _replaced(state: OpticalState, **changes) -> OpticalState:
    """``dataclasses.replace`` for a design that may be cut off at the evaluation plane: the
    whole design it was cut from, which aims the fields at a stop behind the plane, gets the
    same changes (and its system is built afresh), so the aimed light is that of the copy."""
    if isinstance(state, EvaluatedState) and state.whole_design is not None:
        changes["whole_design"] = replace(state.whole_design, **changes)
        changes["whole_optic"] = None
    return replace(state, **changes)


def _stop_of(state: OpticalState) -> tuple[OpticalState, int | None]:
    """The design that holds the stop (``stop_holder``) and the stop's index there."""
    holder = stop_holder(state)
    return holder, stop_index(holder)


def scene_lighting(state: OpticalState) -> tuple[OpticalState, list[str]]:
    """A copy of the bench whose one field is the selected field's light on the axis, as a
    distant scene (or an object point) sends it: centred, with no vergence, and filling the
    aperture that limits it if the field is wider. Also the notes that say what of the field is
    not used. For the image simulation and the star pictures (``star_field``, ``star_test``,
    ``eyepiece_view``).

    Beams swung to the scene's angles pivot where the design's own beams do: at the stop while
    the fields fill it (the source plane is put there), else where the field's beam pivots
    (its ``pivot_z_mm``, kept: a caller that turns the beam itself keeps it with
    ``fields.pivoted``), else on the design's source plane (#582)."""
    light = state.selected_field
    notes = []
    centred: AnyField
    source_z = state.source_z
    if isinstance(light, BeamField):
        if (light.offset_mm or light.offset_x_mm) and not state.fields_fill_stop:
            notes.append("The beam's offset is not used: the picture is imaged with it centred")
        if light.vergence_dioptres != 0.0:
            notes.append("The beam's vergence is not used: a distant scene sends parallel light")
        # A scene's light fills a round pupil at right angles to the axis at every angle, not a
        # laser beam round across itself: ``round_across_beam`` is off.
        centred = replace(
            light,
            angle_deg=0.0,
            angle_x_deg=0.0,
            offset_mm=0.0,
            offset_x_mm=0.0,
            vergence_dioptres=0.0,
            round_across_beam=False,
            vignetting=VignettingFactors(),
        )
        # Beams swung to the scene's angles pivot on the source plane, or at their pivot: put
        # the source plane at a stop they fill. Otherwise leave both where the design has them:
        # the design's beams, and Zemax's file, pivot there (#582). Not on the first lens: a
        # relay images the source plane onto a later lens, and beams swung about the first
        # lens walk off it and are clipped there.
        holder, stop = _stop_of(state)
        if _fills_stop(state):
            assert stop is not None  # a filled stop is a chosen one
            source_z = holder.elements[stop].z
    else:
        centred = replace(light, height_x_mm=0.0, height_y_mm=0.0)
    # A picture's light comes from the scene: uniform.
    lit = _replaced(
        state,
        fields=[centred],
        selected_field_index=0,
        source_z=source_z,
        beam_profile=BeamProfile.UNIFORM,
    )
    if 0.0 < _share_through_on_axis(lit) < 1.0:
        lit = _with_limiting_aperture_filled(lit)
        notes.append(
            "The field is wider than the aperture, so the picture is imaged with the aperture "
            "filled"
        )
    return lit, notes


def _fills_stop(state: OpticalState) -> bool:
    """True if the fields fill the stop (``stop.filled_stop``), the stop perhaps behind the
    evaluation plane (in the whole design, ``stop_holder``)."""
    return filled_stop(stop_holder(state)) is not None


def _share_through_on_axis(state: OpticalState) -> float:
    """The share of the selected field's rays, on the axis, that reach the image plane past
    every round rim. An obstruction's shadow is not counted: it says nothing of the field being
    wider than the aperture (#379). Nor is what a rectangle cuts off: no field fills one (#23)."""
    optic = build_optic(state)
    with obstructions_seen_through(optic), rectangles_seen_through(optic):
        traced = _trace_radii(
            state,
            optic,
            np.zeros(1),
            (state.selected_field.wavelength_nm,),
            pupil_points(PROBE_RAYS),
        )
    return float(traced.arrived.mean())


def _with_limiting_aperture_filled(state: OpticalState) -> OpticalState:
    """A copy of the bench whose field fills what limits it on the axis: the chosen stop, or,
    with none chosen, the round lens or aperture that lets the most of the light filling it
    through (the first of them in the light's path)."""
    if _stop_of(state)[1] is not None:
        return with_stop_filled(state)
    candidates = []
    for index, element in enumerate(state.elements):
        never_stop = is_fold_mirror(element) or isinstance(
            element, (PlacedObstruction, PlacedCubeSection)
        )
        never_stop = never_stop or clear_rectangle_half_sides_mm(element) is not None
        if element.surface_count and not never_stop:
            candidate = copy.deepcopy(_replaced(state, imported_from=None))
            fill_stop_at(candidate, index)  # a scene fills the whole of it
            candidates.append(candidate)
    return max(candidates, key=_share_through_on_axis)


def _mirrors_cut_light(state: OpticalState, angles_deg: np.ndarray, wavelength_nm: float) -> bool:
    """True if a fold mirror cuts any of the light the picture is made from.

    A tilted outline is not the same all round the axis, so light from every radius is traced in
    ``MIRROR_PROBE_AZIMUTHS`` directions round the axis, with the mirrors and without, and the
    light is compared. Where they cut nothing the picture is that of the bench without them.
    """
    if not any(is_fold_mirror(element) for element in state.elements):
        return False
    lights = _scene_lights(state, angles_deg, wavelength_nm)
    bare = _without_mirrors(state)
    return bool(np.any(_arrived(state, lights) != _arrived(bare, lights)))


def _rectangles_cut_light(
    state: OpticalState, angles_deg: np.ndarray, wavelength_nm: float
) -> bool:
    """True if the edge of a rectangular lens, window or aperture cuts any of the light the
    picture is made from, found as ``_mirrors_cut_light`` does. Where none does, the picture is
    traced as that of a round design."""
    if all(clear_rectangle_half_sides_mm(element) is None for element in state.elements):
        return False
    lights = _scene_lights(state, angles_deg, wavelength_nm)
    uncut = _arrived(state, lights, past_rectangles=True)
    return bool(np.any(_arrived(state, lights) != uncut))


def _one_sided_shift_mm(state: OpticalState, angles_deg: np.ndarray, wavelength_nm: float) -> float:
    """How far from being the same all round the axis the picture's image is (mm): the most that
    a central ray, from any direction round the axis and turned back by it, lands from where the
    one from above does. 0 for a bench without a tilted plate, a tilted mirror that sends the light
    back (#588) or an off-axis parabola. A plate
    tilted in parallel light moves the beams but not where they focus, and gives next to
    nothing."""
    if not tilted_plates(state) and not any(
        isinstance(element, PlacedMirror) and (element.is_off_axis or element.is_tilted)
        for element in state.elements
    ):
        return 0.0
    optic, centre = build_optic(state), np.zeros(1)
    lights = _scene_lights(state, angles_deg, wavelength_nm)
    launched, _unaimable = launch_fields_reporting(state, lights, optic, centre, centre)
    rays = trace_rays(optic, join_rays(launched))
    x, y = (
        np.asarray(getattr(rays, name), dtype=float).reshape(angles_deg.size, -1) for name in "xy"
    )
    azimuth = np.linspace(0.0, 2.0 * np.pi, MIRROR_PROBE_AZIMUTHS, endpoint=False)
    outwards = x * np.sin(azimuth) + y * np.cos(azimuth)
    across = x * np.cos(azimuth) - y * np.sin(azimuth)
    apart = np.hypot(outwards - outwards[:, :1], across - across[:, :1])
    return float(np.max(apart, initial=0.0, where=np.isfinite(apart)))


def _one_sided_loss(state: OpticalState, angles_deg: np.ndarray, wavelength_nm: float) -> float:
    """How much the share of the light that a tilted return mirror (#588) lets through differs
    round the axis, at most, from 0 to 1. The mirror puts the light off the middle of the lenses it
    meets again, whose rims may then cut it on one side only, even where it all still focuses in one
    place. 0 without such a mirror. What other edges cut is looked for apart, and left out here."""
    if not has_tilted_mirror(state):
        return 0.0
    lights = _scene_lights(state, angles_deg, wavelength_nm)
    arrived = _arrived(_without_mirrors(state), lights, past_rectangles=True)
    share = arrived.mean(axis=1).reshape(angles_deg.size, -1)
    return float(np.ptp(share, axis=1).max())


def _without_mirrors(state: OpticalState) -> OpticalState:
    """A copy of the bench without its fold mirrors (also in the whole design behind a cut-off
    one, which aims the light)."""

    def unmirrored(design: OpticalState) -> list:
        return [each for each in design.elements if not is_plain_fold(each)]

    changes: dict = {"elements": unmirrored(state)}
    if isinstance(state, EvaluatedState) and state.whole_design is not None:
        changes["whole_design"] = replace(
            state.whole_design, elements=unmirrored(state.whole_design)
        )
        changes["whole_optic"] = None
    return replace(state, **changes)


def _scene_lights(
    state: OpticalState, angles_deg: np.ndarray, wavelength_nm: float
) -> list[AnyField]:
    """The selected field's light from every traced radius, in turn in several directions
    round the axis: beams tilted in x as well as y, object points off the axis in both."""
    selected = state.selected_field
    lights: list[AnyField] = []
    for angle in angles_deg:
        swung = swung_to_angle(state, selected, float(angle))
        for azimuth in np.linspace(0.0, 2.0 * np.pi, MIRROR_PROBE_AZIMUTHS, endpoint=False):
            turned: AnyField
            if isinstance(swung, BeamField):
                slope = float(np.tan(np.radians(chief_ray_angle_deg(state, swung))))
                tilted_y = float(np.degrees(np.arctan(slope * np.cos(azimuth))))
                tilted_x = float(np.degrees(np.arctan(slope * np.sin(azimuth))))
                turned = replace(swung, angle_deg=tilted_y, angle_x_deg=tilted_x)
            else:
                height = swung.height_y_mm
                turned = replace(
                    swung,
                    height_x_mm=height * float(np.sin(azimuth)),
                    height_y_mm=height * float(np.cos(azimuth)),
                )
            lights.append(replace(turned, wavelength_nm=wavelength_nm))
    return lights


def _arrived(
    state: OpticalState, lights: list[AnyField], past_rectangles: bool = False
) -> np.ndarray:
    """For each light, which of ``PROBE_RAYS`` places in its pupil get through the bench; with
    ``past_rectangles``, as if the edges of its rectangles stopped nothing."""
    pupil_x, pupil_y = pupil_points(PROBE_RAYS)
    optic = build_optic(state)
    launched, unaimable = launch_fields_reporting(state, lights, optic, pupil_x, pupil_y)
    with rectangles_seen_through(optic) if past_rectangles else contextlib.nullcontext():
        rays = trace_rays(optic, join_rays(launched))
    arrived = transmitted(rays).reshape(len(lights), -1)
    arrived[list(unaimable)] = False
    return arrived


def _output_is_collimated(state: OpticalState) -> bool:
    """True if neither the field's own rays nor a filled aperture make an image on the image
    plane, and the light of either leaves the lenses collimated (see
    ``wavefront.output_is_collimated``)."""
    waves = [
        trace_wavefronts(each, [each.selected_field], SWEEP_PUPIL_SAMPLES)[0]
        for each in (state, with_stop_filled(state))
    ]
    return not any(w.has_image for w in waves) and any(w.is_collimated for w in waves)


def _pupil_grid() -> tuple[np.ndarray, np.ndarray]:
    """The pupil places traced for rendering, ring by ring from the centre to the rim, each
    ring going round from +y towards +x."""
    radius = np.arange(PUPIL_RINGS)[:, None] / (PUPIL_RINGS - 1)
    angle = 2.0 * np.pi * np.arange(PUPIL_SPOKES) / PUPIL_SPOKES
    return (radius * np.sin(angle)).ravel(), (radius * np.cos(angle)).ravel()


def _at_ray_places(values: np.ndarray, from_middle: np.ndarray) -> np.ndarray:
    """A quantity traced on the polar pupil grid (radii, rings x spokes), interpolated
    between the rings to each ray's distance from the pupil's centre: shape (radii, rays,
    spokes)."""
    grid = values.reshape(values.shape[0], PUPIL_RINGS, PUPIL_SPOKES)
    place = from_middle * (PUPIL_RINGS - 1)
    ring = np.minimum(place.astype(int), PUPIL_RINGS - 2)  # the one inside each ray
    outwards = (place - ring)[None, :, None]
    return grid[:, ring] + outwards * (grid[:, ring + 1] - grid[:, ring])


def _share_through(traced: _Traced, channel: int, rays: int) -> float:
    """The share of the light from ``rays`` places spread over the pupil that gets through on
    the axis, looked up in the traced grid (rings x spokes) as ``render_image`` does."""
    pupil_x, pupil_y = pupil_points(rays)
    from_middle = np.hypot(pupil_x, pupil_y)
    turn = (np.arctan2(pupil_x, pupil_y) / (2.0 * np.pi) % 1.0) * PUPIL_SPOKES
    spoke = turn.astype(int) % PUPIL_SPOKES
    ray = np.arange(rays)
    onwards = turn - np.floor(turn)

    def on_axis(values: np.ndarray) -> np.ndarray:
        table = _at_ray_places(values[channel, :1], from_middle)[0]
        first = table[ray, spoke]
        return first + onwards * (table[ray, (spoke + 1) % PUPIL_SPOKES] - first)

    arrived = on_axis(traced.arrived)
    crossings = [on_axis(each) for shadow in traced.shadows for each in shadow.tables]
    unturned = np.zeros(rays), np.ones(rays)
    through = arrived * open_share_of_all(traced.shadows, crossings, arrived, *unturned, rays)
    return float(np.mean(through))


def _trace_radii(
    state: OpticalState,
    optic: Optic,
    angles_deg: np.ndarray,
    wavelengths: tuple[float, ...],
    pupil: tuple[np.ndarray, np.ndarray],
    past: Collection[str] = (),
) -> _Traced:
    """Trace the light from every radius (its point on the +y axis) at every wavelength, from
    these places in the pupil. ``past`` (see ``shadows_recorded``) names what stops no ray, and
    where the rays cross it is kept (``_Traced.shadows``)."""
    pupil_x, pupil_y = pupil
    lights = [
        replace(swung_to_angle(state, state.selected_field, angle), wavelength_nm=wavelength)
        for wavelength in wavelengths
        for angle in angles_deg
    ]
    launched, unaimable = launch_fields_reporting(state, lights, optic, pupil_x, pupil_y)
    with shadows_recorded(state, optic, past) as shadows:
        rays = trace_rays(optic, join_rays(launched))
    shape = (len(wavelengths), angles_deg.size, pupil_x.size)
    arrived = transmitted(rays).reshape(shape)
    for number in unaimable:
        arrived[np.unravel_index(number, shape[:2])] = False
    x, y = (
        np.where(arrived, np.asarray(getattr(rays, name), dtype=float).reshape(shape), 0.0)
        for name in "xy"
    )
    return _Traced(arrived.astype(float), x, y, [shadow.of_arrived(arrived) for shadow in shadows])


@dataclass
class _Frame:
    """The size of the image to render, and what the cells must be fine enough for."""

    rows: int
    columns: int
    pixel_mm: float
    magnification: float  # next to the axis: image mm per object unit (size only)
    largest_magnification: float  # anywhere on the picture
    blur_pixels: float  # the widest blur's diameter
    inverted: bool  # the picture's top is imaged at the bottom


def _frame(
    traced: _Traced, radii: np.ndarray, half_x: float, half_y: float, pixels: int
) -> _Frame | str:
    """The frame that holds the picture's image; or why there is none."""
    counts = traced.arrived.sum(axis=2)  # channels x radii
    middle = counts.shape[0] // 2
    lit = counts[middle] > 0
    if not (lit[0] and lit[1]):
        return NO_LIGHT_IN_THE_MIDDLE
    with np.errstate(invalid="ignore", divide="ignore"):
        centre_x = traced.x_mm.sum(axis=2) / counts
        centre_y = traced.y_mm.sum(axis=2) / counts
        distance = np.hypot(traced.x_mm - centre_x[:, :, None], traced.y_mm - centre_y[:, :, None])
    distance = np.where(traced.arrived > 0, distance, np.nan)

    # How far from the axis each radius is imaged; beyond the last that is lit, in
    # proportion to it.
    height = centre_y[middle, lit] - centre_y[middle, 0]
    reach = np.interp(radii, radii[lit], np.abs(height))
    last = radii[lit][-1]
    reach = np.where(radii > last, reach * radii / last, reach)
    magnification = float(abs(height[1]) / radii[lit][1])
    corner = float(np.hypot(half_x, half_y))
    corner_reach = float(np.interp(corner, radii, reach))
    frame_x, frame_y = (
        max(float(np.interp(side, radii, reach)), corner_reach * side / corner)
        for side in (half_x, half_y)
    )
    if not min(magnification * half_x, frame_x, frame_y) > 1e-6:
        return "The whole picture is imaged to a point: move the image plane"

    spread = [
        np.percentile(distance[channel, number][np.isfinite(distance[channel, number])], 95)
        for channel in range(counts.shape[0])
        for number in np.flatnonzero((counts[channel] > 0) & (radii <= corner))
    ]
    blur = float(max(spread, default=0.0))
    # The frame is the box round the image of the picture, as Optiland's is: no wider for
    # the blur, so a picture's image fills it, but for what distortion pulls in.
    pixel_mm = 2.0 * frame_x / pixels
    slopes = np.abs(np.diff(reach)) / np.diff(radii)
    inside = radii[1:] <= corner
    return _Frame(
        rows=max(1, int(round(2.0 * frame_y / pixel_mm))),
        columns=pixels,
        pixel_mm=pixel_mm,
        magnification=magnification,
        largest_magnification=max(float(slopes[inside].max(initial=0.0)), magnification),
        blur_pixels=2.0 * blur / pixel_mm,
        inverted=bool(height[1] < 0.0),
    )


def _widest_rms_mm(traced: _Traced, radii: np.ndarray, corner: float) -> float:
    """The largest RMS radius of the spots of the picture's points out to its corner, each
    about the centre of its light in all the wavelengths together, so colour fringes count."""
    widest = 0.0
    for number in np.flatnonzero(radii <= corner):
        arrived = traced.arrived[:, number] > 0
        if arrived.any():
            x_mm, y_mm = traced.x_mm[:, number][arrived], traced.y_mm[:, number][arrived]
            widest = max(widest, float(np.sqrt(np.var(x_mm) + np.var(y_mm))))
    return widest


def _in_cells(picture: np.ndarray, rows: int, columns: int, most_points: int = 8) -> np.ndarray:
    """The picture's mean colour over each of rows x columns cells."""
    # Points per cell along each side, enough to see every pixel of a finer picture.
    across = int(np.clip(np.ceil(picture.shape[1] / columns), 1, most_points))
    down = int(np.clip(np.ceil(picture.shape[0] / rows), 1, most_points))
    row = (np.arange(rows * down) + 0.5) * picture.shape[0] / (rows * down) - 0.5
    column = (np.arange(columns * across) + 0.5) * picture.shape[1] / (columns * across) - 0.5
    places = np.meshgrid(row, column, indexing="ij")
    channels = [
        map_coordinates(picture[:, :, channel], places, order=1, mode="nearest")
        .reshape(rows, down, columns, across)
        .mean(axis=(1, 3))
        for channel in range(picture.shape[2])
    ]
    return np.stack(channels, axis=2)


def _illumination(
    state: OpticalState, angles_deg: np.ndarray, wavelengths: tuple[float, ...]
) -> np.ndarray:
    """The weight of a ray from each radius, for each channel: the light a unit area of the
    picture sends into the aperture the scene's light fills from there, relative to the
    middle. That is the filled stop; for a beam that fills none, the beam itself, pivoting
    where the scene's beams do (``scene_lighting``, #582): the first lens filled sends light
    in off the axis that the beam need not (on FTH100-1064 it was held at 0.80 from 11 deg
    out, where cos^4 is 0.93); for an object point that fills none, the stop or the first lens
    filled (``with_stop_filled``). All 1 if the aperture cannot be filled on the axis."""
    middle = replace(state.selected_field, wavelength_nm=wavelengths[len(wavelengths) // 2])
    single = _replaced(state, fields=[middle])
    own = isinstance(middle, BeamField) and not _fills_stop(single)
    filled = single if own else with_stop_filled(single)
    light = light_from_scene(filled, build_optic(filled), angles_deg, count_blocked=True)
    if not state.has_finite_object:
        # A unit area of the flat chart fills a solid angle of cos^3 at its angle.
        light = light * np.cos(np.radians(angles_deg)) ** 3
    known = np.isfinite(light)
    if not (known[0] and light[0] > 0.0):
        return np.ones((len(wavelengths), angles_deg.size))
    # Where the aperture cannot be filled, as at the last angle where it can.
    sizes = np.abs(angles_deg)
    relative = np.interp(sizes, sizes[known], light[known] / light[0])
    return np.tile(relative, (len(wavelengths), 1))


# ----------------------------------------------------------------------------- rendering


def render_image(
    plan: ImagePlan, progress: Callable[[float], bool] | None = None
) -> ImageSimulationResult | None:
    """Add up the light of a prepared image simulation.

    Parameters
    ----------
    plan : ImagePlan
        From ``prepare_image_simulation``.
    progress : callable, optional
        Called now and then with the share done (0 to 1); if it returns False the work
        stops.

    Returns
    -------
    ImageSimulationResult or None
        None if ``progress`` asked for it to stop.
    """
    if plan.result.unavailable_reason:
        return plan.result
    assert plan.traced is not None
    rows, columns, channels = plan.cells.shape
    rays = plan.result.rays_per_cell
    radius_count = plan.illumination.shape[1]

    # Cell centres in object units; the picture's first row is its top.
    width, height = plan.cell_size
    cell_x = (np.arange(columns) - 0.5 * (columns - 1)) * width
    cell_y = (0.5 * (rows - 1) - np.arange(rows)) * height
    cell_x, cell_y = (grid.ravel() for grid in np.meshgrid(cell_x, cell_y))
    # Where in its cell each ray starts: spread evenly in x and in y, paired at random
    # (the same every time).
    random = np.random.default_rng(0)
    within_x, within_y = ((random.permutation(rays) + 0.5) / rays - 0.5 for _axis in range(2))
    # Where in the pupil each ray goes through: places that cover it evenly, the same for
    # every cell. A traced radius lies on the +y axis, so a cell turned round the axis takes
    # the traced grid's places turned back by as much.
    pupil_x, pupil_y = pupil_points(rays)
    from_middle = np.hypot(pupil_x, pupil_y)
    around = np.arctan2(pupil_x, pupil_y) / (2.0 * np.pi)  # from +y towards +x, in turns
    cell_around = np.arctan2(cell_x, cell_y) / (2.0 * np.pi)

    image = np.zeros((*plan.shape, channels))
    cells_at_once = max(1, DEPOSITS_AT_ONCE // rays)
    pieces = [
        (channel, first)
        for channel in range(channels)
        for first in range(0, rows * columns, cells_at_once)
    ]
    tables: tuple[np.ndarray, ...] = ()
    shadows = plan.traced.shadows
    for done, (channel, first) in enumerate(pieces):
        if first == 0:  # the traced quantities of this channel, at the rays' pupil places
            traced = plan.traced
            tables = tuple(
                _at_ray_places(values[channel], from_middle).ravel()
                for values in (
                    traced.arrived,
                    traced.x_mm,
                    traced.y_mm,
                    *(each for shadow in shadows for each in shadow.tables),
                )
            )
        piece = slice(first, first + cells_at_once)
        value = plan.cells[:, :, channel].ravel()[piece]
        bright = value > 0.0  # black sends no light
        if bright.any():
            x = cell_x[piece][bright][:, None] + within_x * width
            y = cell_y[piece][bright][:, None] + within_y * height
            radius = np.hypot(x, y)
            place = radius / plan.radius_step
            inner = np.minimum(place.astype(int), radius_count - 2)
            share = np.clip(place - inner, 0.0, 1.0)  # towards the outer traced radius
            turn = ((around - cell_around[piece][bright][:, None]) % 1.0) * PUPIL_SPOKES
            spoke = turn.astype(int) % PUPIL_SPOKES
            onwards = turn - np.floor(turn)  # towards the next spoke
            # Each ray's places in the tables: at the spokes either side of it, at the inner
            # traced radius.
            per_radius = rays * PUPIL_SPOKES
            start = inner * per_radius + np.arange(rays) * PUPIL_SPOKES
            first_index = start + spoke
            next_index = start + (spoke + 1) % PUPIL_SPOKES

            def between(values: np.ndarray) -> np.ndarray:
                at_first, at_next = values.take(first_index), values.take(next_index)
                at_inner = at_first + onwards * (at_next - at_first)
                at_first = values.take(first_index + per_radius)
                at_next = values.take(next_index + per_radius)
                at_outer = at_first + onwards * (at_next - at_first)
                return at_inner + share * (at_outer - at_inner)

            arrived, landed_x, landed_y, *crossings = (between(values) for values in tables)
            # Rotate from the traced point on the +y axis round to the ray's own start.
            with np.errstate(invalid="ignore", divide="ignore"):
                sine = np.where(radius > 0.0, x / radius, 0.0)
                cosine = np.where(radius > 0.0, y / radius, 1.0)
                image_x = (cosine * landed_x + sine * landed_y) / arrived
                image_y = (cosine * landed_y - sine * landed_x) / arrived
            if shadows:  # these do not turn: each ray meets them where it now is
                arrived = arrived * open_share_of_all(
                    shadows, crossings, arrived, sine, cosine, rays
                )
            illumination = plan.illumination[channel]
            weight = (
                value[bright][:, None]
                * arrived
                * (illumination[inner] + share * (illumination[inner + 1] - illumination[inner]))
                / rays
            )
            add_light(image[:, :, channel], image_x, image_y, weight, plan.pixel_mm)
        if progress is not None and not progress((done + 1) / len(pieces)):
            return None

    image *= plan.scale
    if plan.result.turned_upright:  # upside down is half a turn, not a mirror image
        image = image[::-1, ::-1]
    if channels == 1:
        image = np.repeat(image, 3, axis=2)
    return replace(plan.result, image=image)


def add_light(
    pixels: np.ndarray, x_mm: np.ndarray, y_mm: np.ndarray, weight: np.ndarray, pixel_mm: float
) -> None:
    """Add each ray's light to the four pixels nearest where it lands, shared between them
    by how near it is. The image is centred on the axis, its first row at the top."""
    rows, columns = pixels.shape
    lit = weight > 0.0
    # Counted with a border of one pixel all round, which catches what falls outside.
    column = x_mm[lit] / pixel_mm + 0.5 * (columns - 1) + 1.0
    row = 0.5 * (rows - 1) - y_mm[lit] / pixel_mm + 1.0
    weight = weight[lit]
    inside = (column >= 0.0) & (column < columns + 1) & (row >= 0.0) & (row < rows + 1)
    column, row, weight = column[inside], row[inside], weight[inside]
    left, top = column.astype(np.intp), row.astype(np.intp)  # both at least 0
    right_share, bottom_share = column - left, row - top
    across = columns + 2
    corner = top * across + left
    bordered = np.zeros((rows + 2) * across)
    for offset, share in (
        (0, (1.0 - bottom_share) * (1.0 - right_share)),
        (1, (1.0 - bottom_share) * right_share),
        (across, bottom_share * (1.0 - right_share)),
        (across + 1, bottom_share * right_share),
    ):
        bordered += np.bincount(corner + offset, weights=weight * share, minlength=bordered.size)
    pixels += bordered.reshape(rows + 2, across)[1:-1, 1:-1]
