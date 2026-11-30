"""A picture as the design images it (#125): blur, distortion, colour and shading at once.

The picture is a flat scene in front of the first lens: for a finite object it lies on the
source plane and has a width in mm; for beams (a scene at infinity) it is a flat chart far
away, with a width in degrees, whose points are in proportion to the tangents of their angles,
so a camera lens without distortion shows it undistorted. It is lit evenly, and the selected
field says how: the width, NA or filled stop of its light (its own place, and a beam's offset,
are not used).

The design is rotationally symmetric, so only points along one radius of the picture are
traced, at one wavelength for each colour channel; every other point follows by rotation.
Then the light is added up on the image plane:

- The picture is divided into small cells, each with its colour. Each cell sends rays from
  places spread evenly over the pupil, each ray from its own spot within the cell, so that
  the cell's whole area is imaged. **The places in the pupil do not turn with the cell**:
  if they did, their pattern would show as rings and swirls about the axis far from focus.
- So each radius is traced from a fine polar grid of pupil places, and a ray of a cell at
  some angle round the axis takes the grid's place that much turned back (between two
  spokes of the grid, on its nearest ring). Where it lands is interpolated between the two
  traced radii either side of its start, then rotated. Rays that are blocked carry
  nothing, so vignetting shows.
- Each ray is also weighted by how much light the scene sends into the system from there,
  taken, as for relative illumination, for a filled aperture (the stop if one is chosen,
  else the front of the first lens; ``vignetting.light_from_scene``), and for a distant
  scene by the cube of the cosine of the angle, for the flat chart's even brightness. So
  the image dims towards its edge (cos^4 for a thin lens at the stop), and further where
  the field's own rays are blocked.

A picture's values are those of an ordinary image file (sRGB): they are turned into light,
which is what adds up, and ``ImageSimulationResult.image`` is light too, 1 being that of a
white picture next to the axis (``shown`` turns it back for display). It is **geometric**:
there is no diffraction, so a very good system looks perfect, and losses in glass and at
surfaces are not included. A collimated output makes no image.

The work is in two steps, so that a window can do the slow one beside its other work:
``prepare_image_simulation`` traces the rays, and ``render_image`` adds up the light (arrays
only: it touches neither the design nor Optiland).

It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from matplotlib.image import imread
from optiland.optic import Optic
from scipy.ndimage import map_coordinates

from raycrafter.core.analysis import transmitted
from raycrafter.core.collimation import compute_collimation
from raycrafter.core.detector import pupil_points
from raycrafter.core.field_sweep import default_max_angle_deg, why_no_sweep
from raycrafter.core.fields import field_height_mm, source_to_lens_mm, swung_to_angle
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import join_rays, launch_fields_reporting, trace_rays
from raycrafter.core.state import AnyField, BeamField, OpticalState
from raycrafter.core.stop import with_stop_filled
from raycrafter.core.vignetting import light_from_scene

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
# The polar grid of pupil places traced at each radius, from which the rays are taken.
PUPIL_RINGS = 24  # from the centre of the pupil to its rim
PUPIL_SPOKES = 128  # round the pupil
FEWEST_RAYS = 100  # from each cell ...
MOST_RAYS = 400  # ... and as many as this where the blur is wide
RAYS_PER_BLUR_PIXEL = 0.3  # rays per pixel of the square of the blur's diameter
IMAGE_MARGIN = 1.06
LARGEST_BLUR_MARGIN = 0.25  # the frame widens for blur by at most this fraction
LATTICE_RANGE = (0.25, 2.0)  # cells across the picture, in image widths in pixels
DEPOSITS_AT_ONCE = 1_000_000  # rays added up between reports of progress
CHESSBOARD_SQUARES = 8
CHESSBOARD_PIXELS = 512
LUMINANCE = np.array([0.2126, 0.7152, 0.0722])  # of red, green and blue, for one wavelength


@dataclass
class ImageSimulationResult:
    """A picture and its image on the image plane.

    ``source`` and ``image`` have shape (rows, columns, 3), the first row at the top (+y)
    and the first column at the left (-x). With nothing to show ``image`` is empty and
    ``unavailable_reason`` says why.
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
    unavailable_reason: str = ""

    @property
    def shown(self) -> np.ndarray:
        """The image as a screen shows it (sRGB, 0 to 1); brighter than white is white."""
        return to_srgb(self.image)


@dataclass
class _Traced:
    """Where the rays from each traced radius land: one for each of a set of pupil places."""

    # Each of shape (channels, radii, rays):
    arrived: np.ndarray  # 1 for a ray that gets through, else 0
    x_mm: np.ndarray  # on the image plane; 0 for a ray that does not get through
    y_mm: np.ndarray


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

    Raises
    ------
    ValueError
        If the file cannot be read as a picture.
    """
    try:
        return as_picture(imread(path))
    except (OSError, SyntaxError) as error:  # Pillow raises SyntaxError for a broken file
        raise ValueError(f"Cannot read the picture {path}: {error}") from error


def as_picture(values: np.ndarray) -> np.ndarray:
    """A grey, colour or see-through picture as an array (rows, columns, 3) of 0 to 1.

    Whole numbers are taken as 0 to the largest their type holds; see-through parts are put
    on white.

    Raises
    ------
    ValueError
        If the array is not a picture.
    """
    values = np.asarray(values)
    if np.issubdtype(values.dtype, np.integer):
        values = values / np.iinfo(values.dtype).max
    values = np.asarray(values, dtype=float)
    if values.ndim == 2:
        values = values[:, :, None]
    if values.ndim != 3 or values.shape[2] not in (1, 2, 3, 4) or min(values.shape[:2]) < 2:
        raise ValueError("A picture is an array of rows x columns, of grey or colour values")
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
    """The picture as the design images it, on the current image plane (see the module
    docstring). It takes a few seconds.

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
        Across the rendered image.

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

    The arguments and errors are those of ``compute_image_simulation``.
    """
    picture = chessboard() if picture is None else as_picture(picture)
    aspect = picture.shape[0] / picture.shape[1]
    wavelengths = _checked_wavelengths(state, wavelengths_nm)
    if not PIXEL_RANGE[0] <= pixels <= PIXEL_RANGE[1]:
        raise ValueError(f"The image must be {PIXEL_RANGE[0]} to {PIXEL_RANGE[1]} pixels across")
    finite = state.has_finite_object
    reason = why_no_sweep(state) or ("" if state.lenses else "No lens on the bench")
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
    )
    if reason:
        return ImagePlan(replace(result, unavailable_reason=reason))

    lit, notes = _lighting(state)
    result.notes = notes
    if compute_collimation(lit).is_collimated:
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

    probe = _trace_radii(lit, optic, angles_deg, wavelengths, pupil_points(PROBE_RAYS))
    frame = _frame(probe, radii, half_x, half_y, pixels)
    if isinstance(frame, str):
        return ImagePlan(replace(result, unavailable_reason=frame))
    rays = int(np.clip(RAYS_PER_BLUR_PIXEL * frame.blur_pixels**2, FEWEST_RAYS, MOST_RAYS))
    traced = _trace_radii(lit, optic, angles_deg, wavelengths, _pupil_grid())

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
    # through, times the number of cells imaged into the pixel.
    middle = len(wavelengths) // 2
    through_on_axis = float(probe.arrived[middle, 0].mean())
    cells_per_pixel = (frame.pixel_mm / frame.magnification) ** 2 / (cell_size[0] * cell_size[1])
    result.half_width_mm = 0.5 * frame.columns * frame.pixel_mm
    result.half_height_mm = 0.5 * frame.rows * frame.pixel_mm
    result.rays_per_cell = rays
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


def _lighting(state: OpticalState) -> tuple[OpticalState, list[str]]:
    """A copy of the bench whose one field is the selected field's light on the axis."""
    light = state.selected_field
    notes = []
    centred: AnyField
    if isinstance(light, BeamField):
        if light.offset_mm != 0.0 and not state.fields_fill_stop:
            notes.append("The beam's offset is not used: the picture is imaged with it centred")
        centred = replace(light, angle_deg=0.0, offset_mm=0.0)
    else:
        centred = replace(light, height_x_mm=0.0, height_y_mm=0.0)
    return replace(state, fields=[centred], selected_field_index=0), notes


def _pupil_grid() -> tuple[np.ndarray, np.ndarray]:
    """The pupil places traced for rendering, ring by ring from the centre to the rim, each
    ring going round from +y towards +x."""
    radius = np.arange(PUPIL_RINGS)[:, None] / (PUPIL_RINGS - 1)
    angle = 2.0 * np.pi * np.arange(PUPIL_SPOKES) / PUPIL_SPOKES
    return (radius * np.sin(angle)).ravel(), (radius * np.cos(angle)).ravel()


def _trace_radii(
    state: OpticalState,
    optic: Optic,
    angles_deg: np.ndarray,
    wavelengths: tuple[float, ...],
    pupil: tuple[np.ndarray, np.ndarray],
) -> _Traced:
    """Trace the light from every radius (its point on the +y axis) at every wavelength, from
    these places in the pupil."""
    pupil_x, pupil_y = pupil
    lights = [
        replace(swung_to_angle(state, state.selected_field, angle), wavelength_nm=wavelength)
        for wavelength in wavelengths
        for angle in angles_deg
    ]
    launched, unaimable = launch_fields_reporting(state, lights, optic, pupil_x, pupil_y)
    rays = trace_rays(optic, join_rays(launched))
    shape = (len(wavelengths), angles_deg.size, pupil_x.size)
    arrived = transmitted(rays).reshape(shape)
    for number in unaimable:
        arrived[np.unravel_index(number, shape[:2])] = False
    x, y = (
        np.where(arrived, np.asarray(getattr(rays, name), dtype=float).reshape(shape), 0.0)
        for name in "xy"
    )
    return _Traced(arrived.astype(float), x, y)


@dataclass
class _Frame:
    """The size of the image to render, and what the cells must be fine enough for."""

    rows: int
    columns: int
    pixel_mm: float
    magnification: float  # next to the axis: image mm per object unit (size only)
    largest_magnification: float  # anywhere on the picture
    blur_pixels: float  # the widest blur's diameter


def _frame(
    traced: _Traced, radii: np.ndarray, half_x: float, half_y: float, pixels: int
) -> _Frame | str:
    """The frame that holds the picture's image; or why there is none."""
    counts = traced.arrived.sum(axis=2)  # channels x radii
    middle = counts.shape[0] // 2
    lit = counts[middle] > 0
    if not (lit[0] and lit[1]):
        return "No light reaches the image plane from the middle of the picture"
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
    margin = min(blur, LARGEST_BLUR_MARGIN * max(frame_x, frame_y))
    half_width_mm = IMAGE_MARGIN * (frame_x + margin)
    half_height_mm = IMAGE_MARGIN * (frame_y + margin)
    pixel_mm = 2.0 * half_width_mm / pixels
    slopes = np.abs(np.diff(reach)) / np.diff(radii)
    inside = radii[1:] <= corner
    return _Frame(
        rows=max(1, int(round(2.0 * half_height_mm / pixel_mm))),
        columns=pixels,
        pixel_mm=pixel_mm,
        magnification=magnification,
        largest_magnification=max(float(slopes[inside].max(initial=0.0)), magnification),
        blur_pixels=2.0 * blur / pixel_mm,
    )


def _in_cells(picture: np.ndarray, rows: int, columns: int) -> np.ndarray:
    """The picture's mean colour over each of rows x columns cells."""
    # Points per cell along each side, enough to see every pixel of a finer picture.
    across = int(np.clip(np.ceil(picture.shape[1] / columns), 1, 8))
    down = int(np.clip(np.ceil(picture.shape[0] / rows), 1, 8))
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
    picture sends into the filled aperture from there, relative to the middle. All 1 if the
    aperture cannot be filled on the axis."""
    middle = replace(state.selected_field, wavelength_nm=wavelengths[len(wavelengths) // 2])
    filled = with_stop_filled(replace(state, fields=[middle]))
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
    # Where in the pupil each ray goes through: places that cover it evenly (as in
    # ``detector.pupil_points``), the same for every cell. A traced radius lies on the +y axis,
    # so a cell turned round the axis takes the traced grid's places turned back by as much.
    pupil_x, pupil_y = pupil_points(rays)
    from_middle = np.hypot(pupil_x, pupil_y)
    ring = (from_middle * (PUPIL_RINGS - 1) + 0.5).astype(int)  # the nearest
    around = np.arctan2(pupil_x, pupil_y) / (2.0 * np.pi)  # from +y towards +x, in turns
    cell_around = np.arctan2(cell_x, cell_y) / (2.0 * np.pi)

    image = np.zeros((*plan.shape, channels))
    cells_at_once = max(1, DEPOSITS_AT_ONCE // rays)
    pieces = [
        (channel, first)
        for channel in range(channels)
        for first in range(0, rows * columns, cells_at_once)
    ]
    for done, (channel, first) in enumerate(pieces):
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
            # Each ray's places in a channel's table: on its ring, at the spokes either side,
            # at the inner traced radius.
            places = PUPIL_RINGS * PUPIL_SPOKES
            start = inner * places + ring * PUPIL_SPOKES
            first_index = start + spoke
            next_index = start + (spoke + 1) % PUPIL_SPOKES

            def between(table: np.ndarray) -> np.ndarray:
                values = table[channel]
                at_first, at_next = values.take(first_index), values.take(next_index)
                at_inner = at_first + onwards * (at_next - at_first)
                at_first = values.take(first_index + places)
                at_next = values.take(next_index + places)
                at_outer = at_first + onwards * (at_next - at_first)
                return at_inner + share * (at_outer - at_inner)

            arrived = between(plan.traced.arrived)
            landed_x, landed_y = between(plan.traced.x_mm), between(plan.traced.y_mm)
            # Rotate from the traced point on the +y axis round to the ray's own start.
            with np.errstate(invalid="ignore", divide="ignore"):
                sine = np.where(radius > 0.0, x / radius, 0.0)
                cosine = np.where(radius > 0.0, y / radius, 1.0)
                image_x = (cosine * landed_x + sine * landed_y) / arrived
                image_y = (cosine * landed_y - sine * landed_x) / arrived
            illumination = plan.illumination[channel]
            weight = (
                value[bright][:, None]
                * arrived
                * (illumination[inner] + share * (illumination[inner + 1] - illumination[inner]))
                / rays
            )
            _add_light(image[:, :, channel], image_x, image_y, weight, plan.pixel_mm)
        if progress is not None and not progress((done + 1) / len(pieces)):
            return None

    image *= plan.scale
    if channels == 1:
        image = np.repeat(image, 3, axis=2)
    return replace(plan.result, image=image)


def _add_light(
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
