"""Rays through focus: a close-up, in the y-z plane, of the rays near the image plane, for
every wavelength of the design at once (#82).

One field (a beam's shape, or an object point) is traced at every wavelength any field of the
design has, whether or not a field has that combination. A meridional fan of rays shows the
aberrations; after the last surface the rays are straight lines, so they are extended from
the image plane to either side of it (never back past the last lens). Heights are measured
from where one chief ray, that at the selected field's wavelength, meets the image plane, so
lateral colour shows as a difference in height.

Each wavelength's **best focus** is where the RMS spot radius of the whole beam is smallest,
as for autofocus. Off axis it need not be where the drawn fan crosses (e.g. with
astigmatism). A wavelength has none where autofocus would find none
(``focusing.real_focus_z``), e.g. its light is blocked, its focus is virtual or its output is
collimated. With a cylindrical lens (#365) it is still the whole beam's best focus, which need
not be where the y-z fan crosses: with the power in x, the fan is parallel and the best focus is
the line focus in x. The plot's height axis says y.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from raycrafter import palette
from raycrafter.core import focusing
from raycrafter.core.analysis import transmitted
from raycrafter.core.field_colours import field_colours
from raycrafter.core.field_launch import (
    pupil_points,
)
from raycrafter.core.image_surface import image_shape, on_vertex_plane
from raycrafter.core.light_guide import light_guide_reason
from raycrafter.core.media import image_index
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields_reporting,
    trace_rays,
)
from raycrafter.core.spot_pupil import spot_pupil
from raycrafter.core.spots import SpotResult, refit_sparse_spots, spot_from_rays
from raycrafter.core.state import AnyField, OpticalState

FAN_RAYS = 15  # across the beam, for each wavelength; odd, so one is the central ray
# The view reaches beyond where the rays cross and the foci by the larger of: this many depths
# of focus (enough to see a diffraction-limited cone narrow and widen), this share of the
# length over which the rays cross (to see an aberrated caustic whole), and a smallest margin
# (so the image plane has room to be dragged). Rob 261214: a fixed widening of the old
# 3 depths of focus showed +-6 mm for a slow beam and cut off a strongly aberrated caustic.
DEPTHS_OF_FOCUS_SHOWN = 1.0
CAUSTIC_MARGIN = 0.5
SMALLEST_MARGIN_MM = 0.5
LARGEST_MARGIN_MM = 100.0
NO_LENS = "No lens on the bench"
# The view is this much longer than the image plane, the foci and that margin need, half the
# extra at each end, to show how the rays arrive and leave.
VIEW_WIDENING = 2.25  # 50% wider than 1.5 (Rob 261214), for dragging the image plane


@dataclass
class WavelengthRays:
    """One wavelength's fan: straight lines from one end of the view to the other."""

    wavelength_nm: float
    start_y_um: np.ndarray  # each ray's height at the start of ``FocalRaysResult.z_range_mm``
    end_y_um: np.ndarray  # and at its end; only rays that reach the image plane are given
    best_focus_mm: float  # from the image plane, positive beyond it; NaN if there is none
    # Each ray's place across the fan, from -1 to +1 (the normalised pupil coordinate it was
    # launched at), which tells its height in the pupil ("Colour by height", #360).
    pupil_y: np.ndarray | None = None


@dataclass
class FocalRaysResult:
    """The rays near the image plane for one field at every wavelength of the design.

    With nothing to show, ``wavelengths`` is empty and ``unavailable_reason`` says why.
    """

    field_index: int  # the field that was traced
    z_range_mm: tuple[float, float]  # of the view, from the image plane
    wavelengths: list[WavelengthRays]  # shortest first
    unavailable_reason: str = ""
    # Where the last lens ends, from the image plane: the rays are straight lines beyond it
    rays_from_mm: float = float("-inf")
    # The colour each of ``wavelengths`` is drawn in (see ``_fan_colours``)
    colours: tuple[str, ...] = ()


def focus_groups(state: OpticalState) -> list[tuple[int, ...]]:
    """The fields' numbers, grouped so that fields differing only in wavelength or colour are
    together, in the order the groups first appear."""
    groups: dict[str, list[int]] = {}
    for index, light in enumerate(state.fields):
        # A beam's vignetting factors are a record of their own, so the shape is compared by repr.
        shape = repr(replace(light, wavelength_nm=0.0, colour=None))
        groups.setdefault(shape, []).append(index)
    return [tuple(group) for group in groups.values()]


def compute_focal_rays(
    state: OpticalState, field_index: int | None = None, fan_rays: int = FAN_RAYS
) -> FocalRaysResult:
    """Trace one field at every wavelength of the design, for a close-up of its focus.

    Parameters
    ----------
    state : OpticalState
        The bench.
    field_index : int, optional
        The field whose beam or object point is traced; the selected one if left out. The
        heights are measured from its chief ray at the selected field's wavelength.
    fan_rays : int, optional
        How many rays across the fan of each wavelength (odd); 7 while the window colours the
        rays by height (#360), so that they are the side view's.

    Raises
    ------
    IndexError
        If there is no such field.
    """
    if field_index is None:
        field_index = state.selected_field_index
    if not 0 <= field_index < len(state.fields):
        raise IndexError(f"There is no field {field_index}")
    reason = light_guide_reason(state, "focal_rays") or ("" if state.focusing_elements else NO_LENS)
    if reason:
        return _nothing(field_index, reason)

    wavelengths = sorted({light.wavelength_nm for light in state.fields})
    traced: list[AnyField] = [
        replace(state.fields[field_index], wavelength_nm=wavelength) for wavelength in wavelengths
    ]
    optic = build_optic(state)
    fan_x, fan_y = pupil_points("line_y", fan_rays)
    pattern = spot_pupil()
    spot_x, spot_y = pattern.x, pattern.y
    # Each wavelength's rays: its fan's, then its spot's.
    pupil_x, pupil_y = np.concatenate([fan_x, spot_x]), np.concatenate([fan_y, spot_y])
    launched, _unaimable = launch_fields_reporting(
        state, traced, optic, pupil_x, pupil_y, drawn_in=slice(0, fan_rays)
    )
    rays = trace_rays(optic, join_rays(launched))
    through = transmitted(rays)
    y = np.asarray(rays.y, dtype=float)
    slope_y = np.asarray(rays.M, dtype=float) / np.asarray(rays.N, dtype=float)
    # The rays are drawn against planes, so from where they cross the image's vertex plane.
    x = np.asarray(rays.x, dtype=float)
    slope_x = np.asarray(rays.L, dtype=float) / np.asarray(rays.N, dtype=float)
    y = on_vertex_plane(state, x, y, slope_x, slope_y)[1]

    spots = []
    for number, wavelength in enumerate(wavelengths):
        first = number * pupil_x.size
        spot_rays = slice(first + fan_rays, first + pupil_x.size)
        index = image_index(state, wavelength)
        spots.append(
            spot_from_rays(
                rays,
                wavelength * 1e-3,
                spot_rays,
                weights=pattern.weights(state, traced[number]),
                drawn=pattern.drawn,
                gaussian_radii=pattern.gaussian_radii(state, traced[number]),
                image_index=index,
                image_shape=image_shape(state),
                pupil_points=(spot_x, spot_y),
            )
        )

    foci, depths = [], []
    for spot in refit_sparse_spots(state, optic, traced, spots):
        focus = real_focus_mm(state, spot)
        if np.isfinite(focus):
            depths.append(spot.depth_of_focus_mm)
        foci.append(focus)

    if not through.any():
        return _nothing(field_index, "No light reaches the image plane")
    real_foci = [focus for focus in foci if np.isfinite(focus)]
    if not real_foci:
        return _nothing(field_index, "No real focus: it is virtual, or the output is collimated")

    fans = [
        slice(number * pupil_x.size, number * pupil_x.size + fan_rays)
        for number in range(len(wavelengths))
    ]
    crossings = np.concatenate([_crossings_mm(y[fan], slope_y[fan], through[fan]) for fan in fans])
    first = min(0.0, *real_foci, *crossings)
    last = max(0.0, *real_foci, *crossings)
    margin = max(
        DEPTHS_OF_FOCUS_SHOWN * max(depths), CAUSTIC_MARGIN * (last - first), SMALLEST_MARGIN_MM
    )
    margin = min(margin, LARGEST_MARGIN_MM)
    rays_from_mm = state.last_back_z_ignoring_mirrors() - state.image_z
    start = max(first - margin, rays_from_mm)
    end = last + margin
    centre_mm = _chief_height_mm(state, wavelengths, y, through, pupil_x.size, fan_rays)

    result = []
    for number, (wavelength, fan) in enumerate(zip(wavelengths, fans)):
        arrived = through[fan]
        height, slope = y[fan][arrived] - centre_mm, slope_y[fan][arrived]
        result.append(
            WavelengthRays(
                wavelength_nm=wavelength,
                start_y_um=(height + slope * start) * 1000.0,
                end_y_um=(height + slope * end) * 1000.0,
                best_focus_mm=foci[number],
                pupil_y=fan_y[arrived],
            )
        )
    return FocalRaysResult(
        field_index,
        (float(start), float(end)),
        result,
        rays_from_mm=float(rays_from_mm),
        colours=_fan_colours(state, field_index, wavelengths),
    )


def _fan_colours(
    state: OpticalState, field_index: int, wavelengths: list[float]
) -> tuple[str, ...]:
    """With one wavelength in the design, the field's own colour, as the side view draws it.
    With several, one for each wavelength, to tell the fans apart."""
    if len(wavelengths) == 1:
        return (field_colours(state)[field_index],)
    return tuple(palette.curve_colours(wavelengths))


def extended_rays(
    result: FocalRaysResult, rays: WavelengthRays, left_mm: float, right_mm: float
) -> tuple[tuple[float, float], WavelengthRays]:
    """One wavelength's fan drawn out to fill a view from ``left_mm`` to ``right_mm`` (from the
    image plane) wider than the result's, never back past the last lens: the new z range and
    the rays, with their heights at its ends."""
    z_start, z_end = result.z_range_mm
    start = max(min(z_start, left_mm), min(z_start, result.rays_from_mm))
    end = max(z_end, right_mm)
    slope = (rays.end_y_um - rays.start_y_um) / (z_end - z_start)
    return (start, end), replace(
        rays,
        start_y_um=rays.start_y_um + slope * (start - z_start),
        end_y_um=rays.end_y_um + slope * (end - z_end),
    )


def _crossings_mm(y: np.ndarray, slope_y: np.ndarray, through: np.ndarray) -> np.ndarray:
    """Where a fan's rays cross its central ray, from the image plane (mm): the length of its
    caustic, as longitudinal aberration. None if the central ray is blocked; crossings
    further than ``LARGEST_MARGIN_MM`` (near-parallel rays) are left out."""
    middle = y.size // 2
    if not through[middle]:
        return np.empty(0)
    height = (y - y[middle])[through]
    slope = (slope_y - slope_y[middle])[through]
    meets = np.abs(slope) > 1e-12
    crossings = -height[meets] / slope[meets]
    return crossings[np.abs(crossings) <= LARGEST_MARGIN_MM]


def _nothing(field_index: int, reason: str) -> FocalRaysResult:
    """A result with nothing in it but the reason why."""
    return FocalRaysResult(field_index, (0.0, 0.0), [], reason)


def real_focus_mm(state: OpticalState, spot: SpotResult) -> float:
    """Where a spot's rays have their best focus, from the image plane (mm, positive beyond
    it); NaN if they come to no real focus (``focusing.real_focus_z``, as autofocus uses)."""
    focus_z = focusing.real_focus_z(state, spot)
    return float("nan") if focus_z is None else focus_z - state.image_z


def _chief_height_mm(
    state: OpticalState,
    wavelengths: list[float],
    y: np.ndarray,
    through: np.ndarray,
    rays_per_wavelength: int,
    fan_rays: int,
) -> float:
    """The height heights are measured from: the central ray of the fan at the selected
    field's wavelength, where it meets the image plane. If it is blocked, the mean height
    of the light that gets there."""
    number = wavelengths.index(state.selected_field.wavelength_nm)
    chief = number * rays_per_wavelength + fan_rays // 2
    return float(y[chief]) if through[chief] else float(y[through].mean())
