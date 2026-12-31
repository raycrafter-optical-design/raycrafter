"""What RayCrafter's own analyses say of a design as a SCAN LENS (#593, recipe C), beside what
``searched_design.measure`` says of any found design: how even, how flat and how telecentric the
field is, and how well the spot keeps in step with the mirror. It has no Qt code.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from raycrafter.core import focusing
from raycrafter.core.design_summary import compute_design_summary
from raycrafter.core.distortion import compute_distortion
from raycrafter.core.fast_trace import Light
from raycrafter.core.searched_design import (
    FARTHEST_REFOCUS_DEPTHS_OF_FOCUS,
    DesignMeasures,
    _each_field,
    _plain,
    _selected,
    each_in_focus,
    focus_each_wavelength,
    measure,
    reported_fields,
    shares_through,
)
from raycrafter.core.state import OpticalState
from raycrafter.core.telecentricity import compute_incident_angles
from raycrafter.core.tolerancing import SEARCH_PUPIL_SAMPLES, judged_waves
from raycrafter.core.transmission import compute_transmission
from raycrafter.core.wavefront_results import compute_psf
from raycrafter.lenscatalog.catalog import LensCatalog

GRID_POINTS = 3  # of the distortion analysis, whose curve against angle is what is used
MOST_REFOCUS_STEPS = 4  # an image plane that is far off at first is approached in steps


@dataclass
class ScanMeasures:
    """How a design does as a scan lens.

    Attributes
    ----------
    evenness : float
        The lowest Strehl ratio of the axis, half and full scan as a share of the highest
        (1: the field is even).
    edge_brightness : float or None
        The light that arrives at the full scan as a share of that on the axis, at the worst
        wavelength: rays cut at rims, and what glass and coatings pass. None where a loss is
        not known.
    curvature_mm : float or None
        How far the focus of the full scan (the tangential or the sagittal one, whichever is
        further) is from that of the axis along the light. 0: a flat field.
    depth_of_focus_mm : float
        How far from its focus a perfect beam still has a Strehl ratio of 0.8 (each way, at
        the middle wavelength), to judge ``curvature_mm`` by:
        with the plane midway, a curvature of twice this still leaves both ends in focus.
    telecentric_deg : float
        The largest angle to the axis, over the scan, at which the middle of the beam reaches
        the image. 0: telecentric.
    f_theta_percent, f_tan_theta_percent : float
        The largest distance over the scan between the spot and where it would be if its height
        were the focal length times the angle, or times its tangent, in per cent of that.
    """

    evenness: float
    edge_brightness: float | None
    curvature_mm: float | None
    depth_of_focus_mm: float
    telecentric_deg: float
    f_theta_percent: float
    f_tan_theta_percent: float

    def to_plain(self) -> dict:
        """As plain data, for JSON."""
        return _plain(asdict(self))


def refocus_evenly(state: OpticalState, light: Light) -> float:
    """Put the image plane where the WORST point of the field, over angles and wavelengths, is
    best, and return its z: the one flat plane that makes the field even. How each point's squared
    wavefront error changes with the plane is known from its rays (``focus_parabola``)."""
    f_number = compute_design_summary(state).f_number or 10.0
    wavelength_mm = light.wavelengths_nm[light.reference] * 1e-6
    reach_mm = FARTHEST_REFOCUS_DEPTHS_OF_FOCUS * wavelength_mm * f_number**2
    trials = np.linspace(-reach_mm, reach_mm, 601)
    for _ in range(MOST_REFOCUS_STEPS):
        waves = judged_waves(state, list(state.fields), SEARCH_PUPIL_SAMPLES)
        error, slope, curve = np.array([wave.focus_parabola() for wave in waves]).T
        worst = np.max(error + 2.0 * slope * trials[:, None] + curve * trials[:, None] ** 2, axis=1)
        moved = float(trials[int(np.nanargmin(worst))]) if np.isfinite(worst).any() else 0.0
        focusing.set_image_z(state, state.image_z + moved)
        if abs(moved) < 0.5 * reach_mm:
            break
    return state.image_z


def measure_scan(state: OpticalState, light: Light, catalog: LensCatalog) -> DesignMeasures:
    """``searched_design.measure``, with the focus set for each wavelength by itself where one is used
    at a time (``Light.own_focus``)."""
    measures = measure(state, light, catalog)
    if light.own_focus:
        focus_each_wavelength(measures, state, len(light.wavelengths_nm))
    return measures


def _strehls(state: OpticalState, light: Light) -> np.ndarray:
    """The Strehl ratio of each field, each wavelength in its own focus with ``Light.own_focus``."""
    if light.own_focus:
        try:
            return each_in_focus(state, len(light.wavelengths_nm))[0]
        except ValueError:  # no light of a field gets through
            return np.zeros(1)
    return np.array([compute_psf(each, with_picture=False).strehl for each in _each_field(state)])


def field_at_a_glance(state: OpticalState, light: Light) -> tuple[float, float, float]:
    """The lowest Strehl ratio of a design's fields, the least share of a field's light that
    gets through, and the largest angle to the axis of a chief ray at the image."""
    strehls = _strehls(state, light)
    summary = compute_design_summary(state)
    through = shares_through(state, summary)
    last = _selected(state, len(state.fields) - 1)
    angle_deg = compute_incident_angles(last).largest_chief_angle_deg
    return float(np.nan_to_num(strehls).min()), min(through), angle_deg


def scan_measures(
    state: OpticalState, light: Light, measures: DesignMeasures, catalog: LensCatalog
) -> ScanMeasures:
    """The scan lens's own measures of a design whose fields are those of ``searched_design``
    (the axis, half and full scan at each wavelength), on the image plane it has."""
    wavelength_count = len(light.wavelengths_nm)
    edge = (len(reported_fields(light)) - 1) * wavelength_count
    telecentric, f_theta, f_tan = [], [], []
    for number in range(wavelength_count):
        at_edge = _selected(state, edge + number)
        telecentric.append(compute_incident_angles(at_edge).largest_chief_angle_deg)
        distortion = compute_distortion(at_edge, grid_points=GRID_POINTS, mapping="f-theta")
        f_theta.append(_largest(distortion.f_theta_percent))
        f_tan.append(_largest(distortion.f_tan_percent))
    summary = compute_design_summary(_selected(state, light.reference))
    f_number = summary.f_number or float("nan")
    curvature = [
        abs(focus)
        for focus in (measures.tangential_focus_mm, measures.sagittal_focus_mm)
        if focus is not None and np.isfinite(focus)
    ]
    through = shares_through(state, summary)
    brightness: float | None = 1.0
    for number in range(wavelength_count):
        shares = []
        for field_index in (number, edge + number):
            passed = compute_transmission(state, field_index, catalog)
            if passed.unavailable_reason or not np.isfinite(passed.total):
                break
            shares.append(passed.total * through[field_index])
        if len(shares) < 2 or not shares[0]:
            brightness = None
            break
        assert brightness is not None
        brightness = min(brightness, shares[1] / shares[0])
    return ScanMeasures(
        evenness=min(measures.strehl) / max(max(measures.strehl), 1e-9),
        edge_brightness=brightness,
        curvature_mm=max(curvature) if curvature else None,
        depth_of_focus_mm=2.0 * light.wavelengths_nm[light.reference] * 1e-6 * f_number**2,
        telecentric_deg=float(np.nanmax(telecentric)) if np.isfinite(telecentric).any() else np.nan,
        f_theta_percent=max(f_theta),
        f_tan_theta_percent=max(f_tan),
    )


def _largest(percent: np.ndarray) -> float:
    """The largest size of a curve of percentages; NaN if there is none."""
    known = np.abs(np.asarray(percent, dtype=float))
    known = known[np.isfinite(known)]
    return float(known.max()) if len(known) else float("nan")
