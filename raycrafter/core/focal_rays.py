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
astigmatism). A wavelength has none if its light is blocked, its focus is virtual (in front
of the back of the last lens) or its output is collimated.

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import numpy as np

from raycrafter.core.analysis import (
    SPOT_RINGS,
    SpotResult,
    refit_sparse_spots,
    spot_from_rays,
    transmitted,
)
from raycrafter.core.beam_profile import spot_weights, weighted_mean
from raycrafter.core.image_surface import (
    ImageShape,
    image_shape,
    on_shifted_image,
    on_vertex_plane,
)
from raycrafter.core.media import image_index
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import join_rays, launch_fields, pupil_points, trace_rays
from raycrafter.core.state import AnyField, OpticalState

CURVED_FOCUS_STEPS = 4  # of ``best_offset_on_image``; each gains many digits
FAN_RAYS = 15  # across the beam, for each wavelength; odd, so one is the central ray
DEPTHS_OF_FOCUS_SHOWN = 3.0  # the view reaches this many depths of focus beyond the foci
SMALLEST_MARGIN_MM = 0.01
LARGEST_MARGIN_MM = 100.0
# The view is this much longer than the image plane, the foci and that margin need, half the
# extra at each end, to show how the rays arrive and leave.
VIEW_WIDENING = 1.5
FURTHEST_FOCUS_MM = 2000.0  # a focus further than this from the image plane is none
COLLIMATED_NA = 1e-4  # a cone narrower than this has no focus worth showing


@dataclass
class WavelengthRays:
    """One wavelength's fan: straight lines from one end of the view to the other."""

    wavelength_nm: float
    start_y_um: np.ndarray  # each ray's height at the start of ``FocalRaysResult.z_range_mm``
    end_y_um: np.ndarray  # and at its end; only rays that reach the image plane are given
    best_focus_mm: float  # from the image plane, positive beyond it; NaN if there is none


@dataclass
class FocalRaysResult:
    """The rays near the image plane for one field at every wavelength of the design.

    With nothing to show, ``wavelengths`` is empty and ``unavailable_reason`` says why.
    """

    field_index: int  # the field that was traced
    z_range_mm: tuple[float, float]  # of the view, from the image plane
    wavelengths: list[WavelengthRays]  # shortest first
    unavailable_reason: str = ""


def focus_groups(state: OpticalState) -> list[tuple[int, ...]]:
    """The fields' numbers, grouped so that fields differing only in wavelength or colour are
    together, in the order the groups first appear."""
    groups: dict[tuple, list[int]] = {}
    for index, light in enumerate(state.fields):
        shape = asdict(light)
        del shape["wavelength_nm"], shape["colour"]
        groups.setdefault(tuple(shape.items()), []).append(index)
    return [tuple(group) for group in groups.values()]


def compute_focal_rays(state: OpticalState, field_index: int | None = None) -> FocalRaysResult:
    """Trace one field at every wavelength of the design, for a close-up of its focus.

    Parameters
    ----------
    state : OpticalState
        The bench.
    field_index : int, optional
        The field whose beam or object point is traced; the selected one if left out. The
        heights are measured from its chief ray at the selected field's wavelength.

    Raises
    ------
    IndexError
        If there is no such field.
    """
    if field_index is None:
        field_index = state.selected_field_index
    if not 0 <= field_index < len(state.fields):
        raise IndexError(f"There is no field {field_index}")
    if not state.lenses:
        return _nothing(field_index, "No lens on the bench")

    wavelengths = sorted({light.wavelength_nm for light in state.fields})
    traced: list[AnyField] = [
        replace(state.fields[field_index], wavelength_nm=wavelength) for wavelength in wavelengths
    ]
    optic = build_optic(state)
    fan_x, fan_y = pupil_points("line_y", FAN_RAYS)
    spot_x, spot_y = pupil_points("hexapolar", SPOT_RINGS)
    # Each wavelength's rays: its fan's, then its spot's.
    pupil_x, pupil_y = np.concatenate([fan_x, spot_x]), np.concatenate([fan_y, spot_y])
    rays = trace_rays(optic, join_rays(launch_fields(state, traced, optic, pupil_x, pupil_y)))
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
        spot_rays = slice(first + FAN_RAYS, first + pupil_x.size)
        weights = spot_weights(state, traced[number], spot_x, spot_y)
        index = image_index(state, wavelength)
        spots.append(
            spot_from_rays(
                rays,
                wavelength * 1e-3,
                spot_rays,
                brightness=weights,
                image_index=index,
                image_shape=image_shape(state),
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

    margin = np.clip(DEPTHS_OF_FOCUS_SHOWN * max(depths), SMALLEST_MARGIN_MM, LARGEST_MARGIN_MM)
    start = min(0.0, *real_foci) - margin
    end = max(0.0, *real_foci) + margin
    extra = 0.5 * (VIEW_WIDENING - 1.0) * (end - start)
    start = max(start - extra, state.last_back_z_ignoring_mirrors() - state.image_z)
    end += extra
    centre_mm = _chief_height_mm(state, wavelengths, y, through, pupil_x.size)

    result = []
    for number, wavelength in enumerate(wavelengths):
        fan = slice(number * pupil_x.size, number * pupil_x.size + FAN_RAYS)
        arrived = through[fan]
        height, slope = y[fan][arrived] - centre_mm, slope_y[fan][arrived]
        result.append(
            WavelengthRays(
                wavelength_nm=wavelength,
                start_y_um=(height + slope * start) * 1000.0,
                end_y_um=(height + slope * end) * 1000.0,
                best_focus_mm=foci[number],
            )
        )
    return FocalRaysResult(field_index, (float(start), float(end)), result)


def _nothing(field_index: int, reason: str) -> FocalRaysResult:
    """A result with nothing in it but the reason why."""
    return FocalRaysResult(field_index, (0.0, 0.0), [], reason)


def real_focus_mm(state: OpticalState, spot: SpotResult) -> float:
    """Where a spot's rays have their best focus, from the image plane (mm, positive beyond
    it); NaN if there is none to show: too little light, a collimated output, or a focus that
    is virtual (in front of the back of the last lens) or very far off."""
    if spot.position_x.size < 3 or not spot.numerical_aperture > COLLIMATED_NA:
        return float("nan")
    focus = best_offset_on_image(
        spot.image_shape,
        spot.position_x,
        spot.position_y,
        spot.slope_x,
        spot.slope_y,
        spot.weight,
    )
    behind_lens = state.image_z + focus > state.last_back_z_ignoring_mirrors()
    return focus if behind_lens and abs(focus) <= FURTHEST_FOCUS_MM else float("nan")


def best_focus_offset(positions: tuple, slopes: tuple, weights: np.ndarray) -> float:
    """The offset t along z that minimises the RMS radius of straight rays at
    position + slope t, from setting its derivative to zero:
    t = -(cov(x, x') + cov(y, y')) / (var(x') + var(y')), each ray counted by its weight."""
    covariance = variance = 0.0
    for position, slope in zip(positions, slopes):
        from_mean = slope - weighted_mean(slope, weights)
        covariance += weighted_mean(
            (position - weighted_mean(position, weights)) * from_mean, weights
        )
        variance += weighted_mean(from_mean**2, weights)
    return float(-covariance / variance) if variance > 0.0 else float("nan")


def best_offset_on_image(
    shape: ImageShape,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    slope_x: np.ndarray,
    slope_y: np.ndarray,
    weights: np.ndarray,
    coordinates: str = "xy",
) -> float:
    """How far (mm) to move the image surface for the smallest RMS of these rays on it, taken
    over the ``coordinates`` given ("x", "y" or "xy"); NaN if they have no focus.

    The rays end on the image surface where it is. For a flat image this is
    ``best_focus_offset``; for a curved one that is repeated from each new place.
    """
    offset = 0.0
    for _attempt in range(1 if shape.is_flat else CURVED_FOCUS_STEPS):
        x, y, rate_x, rate_y = on_shifted_image(shape, x_mm, y_mm, slope_x, slope_y, offset)
        pairs = {"x": (x, rate_x), "y": (y, rate_y)}
        offset += best_focus_offset(
            tuple(pairs[name][0] for name in coordinates),
            tuple(pairs[name][1] for name in coordinates),
            weights,
        )
        if not math.isfinite(offset):
            break
    return offset


def _chief_height_mm(
    state: OpticalState,
    wavelengths: list[float],
    y: np.ndarray,
    through: np.ndarray,
    rays_per_wavelength: int,
) -> float:
    """The height heights are measured from: the central ray of the fan at the selected
    field's wavelength, where it meets the image plane. If it is blocked, the mean height
    of the light that gets there."""
    number = wavelengths.index(state.selected_field.wavelength_nm)
    chief = number * rays_per_wavelength + FAN_RAYS // 2
    return float(y[chief]) if through[chief] else float(y[through].mean())
