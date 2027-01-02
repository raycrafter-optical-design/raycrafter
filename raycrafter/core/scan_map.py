"""The Strehl ratio and the RMS wavefront error over both angles of a scan, as a map (#645).

A sweep against angle (``wavefront_results.compute_wavefront_vs_field``) follows one line of a scan, from
0 to the largest angle of the fast scanner. ``compute_scan_map`` covers the whole scan, both signs of each
angle, so that it shows the corners and a result that is lopsided, as off-axis parabolas give.

It needs two scanners that move the beam in different directions (``map_scanners``), else
``scan_map_reason`` says why there is none. The map has an even grid of its own, not the design's fields,
as some scan patterns have only lines and corners. Each cell is the selected field with those two scanners
turned to the cell's angles; any other scanner stays where that field has it. The fields are traced together,
and ``wavefront_results.judge_waves`` turns their waves into the two numbers, as it does for the curves: a
cell is what the curve shows at that angle.

What a picture of the map says (``cell_text``, ``is_marked``, ``cell_colour``, ``ink_on``) is here
too, for the window and the report to share. It has no Qt code.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from raycrafter import palette
from raycrafter.core import field_names, scanners
from raycrafter.core.error_sources import error_sources, source_lines
from raycrafter.core.evaluation_plane import evaluated_state, evaluation_plane_text
from raycrafter.core.focal_bow import FocalSheet
from raycrafter.core.light_guide import light_guide_reason
from raycrafter.core.own_focus import ignores_field_curvature
from raycrafter.core.pupil_wave import PupilWave
from raycrafter.core.reference_sphere import carried
from raycrafter.core.state import AnyField, BeamField, EvaluatedState, OpticalState, PlacedMirror
from raycrafter.core.strehl_bound import NOTHING_KNOWN, bound_text
from raycrafter.core.thin_lens_note import thin_lens_note
from raycrafter.core.wavefront import (
    DIFFRACTION_LIMIT_RMS_WAVES,
    DIFFRACTION_LIMIT_STREHL,
    SWEEP_PUPIL_SAMPLES,
    trace_wavefronts,
)
from raycrafter.core.wavefront_results import WaveQuality, judge_waves, with_points

GRID_SIZES = (5, 9)  # cells each way, as the window offers them; the first by default
LARGEST_GRID = 21
# Two scanners whose directions differ by less than this (degrees) move the beam the same way.
LEAST_ANGLE_BETWEEN_DEG = 5.0
NO_MAP_REASON = "Needs two scanners that move the beam in different directions"
BEHIND_PLANE_TEXT = ", both in front of the evaluation plane"  # why, if the whole design has a map

STREHL, RMS_WAVEFRONT = VIEWS = ("Strehl", "RMS wavefront")
VALUE_LABELS = {STREHL: "Strehl ratio", RMS_WAVEFRONT: "RMS wavefront (waves)"}
NO_LIGHT_TEXT = "no light"
NO_VALUE_TEXT = "\N{EN DASH}"
CUT_TEXT = "part of the light is cut off"


@dataclass
class ScanMapResult:
    """The Strehl ratio and RMS wavefront error over two scan angles, at one wavelength.

    The arrays have a row for each of ``up_deg`` and a column for each of ``across_deg``, lowest
    angle first. With no map they are empty and ``unavailable_reason`` says why.

    Attributes
    ----------
    field_index : int
        The selected field, whose beam is scanned.
    wavelength_nm : float
        Its wavelength.
    across_name, up_name : str
        The two scanners (``field_names.axis_names``): the one that moves the beam more in x is across.
    across_deg, up_deg : numpy.ndarray
        Their scan angles (optical, degrees), from one end of the scan to the other.
    strehl, strehl_bound, rms_waves, lit, vignetted : numpy.ndarray
        As ``wavefront_results.WaveQuality``'s, for each cell.
    beam : str
        Which beam is scanned, e.g. "3 mm beam", if the design scans several; else "".
    others : str
        Where any other scanner stays, e.g. "GVS011 at 2.00°"; "" with two scanners.
    collimated : bool
        True where the output is collimated: the wavefronts are compared with plane waves.
    evaluation_plane : str
        "at the evaluation plane, z = .. mm" while that is not the image plane; else "".
    notes : list of str
        What to bear in mind.
    sheet : FocalSheet or None
        Where field curvature and tilt are not counted, the sheet the cells' foci lie on (#646).
    at_own_foci : bool
        True where each cell is judged at its own best focus, False where all are on the plane.
    sources : list of dict
        What each cell's error is made of (``error_sources``), row by row; empty if not asked for.
    """

    field_index: int
    wavelength_nm: float
    across_name: str = ""
    up_name: str = ""
    across_deg: np.ndarray = field(default_factory=lambda: np.empty(0))
    up_deg: np.ndarray = field(default_factory=lambda: np.empty(0))
    strehl: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    strehl_bound: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    rms_waves: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    lit: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=bool))
    vignetted: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=bool))
    beam: str = ""
    others: str = ""
    collimated: bool = False
    evaluation_plane: str = ""
    notes: list[str] = field(default_factory=list)
    unavailable_reason: str = ""
    sheet: FocalSheet | None = None
    at_own_foci: bool = False
    thin_lens_note: str = ""  # also the first of the notes (``thin_lens_note``)
    sources: list[dict[str, float]] = field(default_factory=list)

    def values(self, view: str) -> np.ndarray:
        """The numbers of one of ``VIEWS``."""
        return self.strehl if view == STREHL else self.rms_waves


def map_scanners(state: OpticalState) -> tuple[int, int] | None:
    """The two scanners a map is over, across and up, as their places among
    ``scanners.scanning_mirrors``: the fast one, and the first on the path that moves the beam in
    another direction. None where no two do. Cheap: it traces nothing."""
    mirrors = scanners.scanning_mirrors(state)
    if len(mirrors) < 2:
        return None
    fast = scanners.fast_number(state)
    order = [fast, *(number for number in range(len(mirrors)) if number != fast)]
    turning = [number for number in order if _largest_angle_deg(mirrors[number]) > 0.0]
    for place, first in enumerate(turning):
        for second in turning[place + 1 :]:
            (x1, y1), (x2, y2) = (
                scanners.scan_direction(mirrors[number]) for number in (first, second)
            )
            if abs(x1 * y2 - y1 * x2) >= math.sin(math.radians(LEAST_ANGLE_BETWEEN_DEG)):
                return (second, first) if abs(x2) > abs(x1) + 1e-9 else (first, second)
    return None


def _largest_angle_deg(mirror: PlacedMirror) -> float:
    return 0.0 if mirror.scan is None else mirror.scan.max_angle_deg


def one_way_reason(state: OpticalState) -> str:
    """Why two or more scanners give no map: they all move the beam the same way (#652). "" if they do not,
    or fewer than two turn. Cheap: it traces nothing."""
    mirrors = scanners.scanning_mirrors(state)
    turning = [number for number, each in enumerate(mirrors) if _largest_angle_deg(each) > 0.0]
    if len(turning) < 2 or map_scanners(state) is not None:
        return ""
    names = [field_names.axis_names(state)[number] for number in turning]
    along_x, along_y = (abs(part) for part in scanners.scan_direction(mirrors[turning[0]]))
    off_axis_deg = math.degrees(math.atan2(min(along_x, along_y), max(along_x, along_y)))
    way = "in " + ("x" if along_x > along_y else "y")
    if off_axis_deg > field_names.NEAR_AXIS_DEG:
        way = "in the same direction"
    both = "both" if len(names) == 2 else "all"
    return (
        f"{', '.join(names[:-1])} and {names[-1]} {both} scan {way}. "
        "Turn one of them by 90\N{DEGREE SIGN} to scan an area."
    )


def scan_map_reason(state: OpticalState) -> str:
    """Why there is no map over the scan; "" if there is one."""
    reason = light_guide_reason(state, "scan_map")
    if reason:
        return reason
    if map_scanners(state) is None or not scanners.is_scanned(state, state.selected_field):
        whole = state.whole_design if isinstance(state, EvaluatedState) else None
        cut_short = whole is not None and map_scanners(whole) is not None
        if cut_short:
            return NO_MAP_REASON + BEHIND_PLANE_TEXT
        return one_way_reason(state) or NO_MAP_REASON
    return "" if state.focusing_elements else "No lens on the bench"


def same_map_field_index(state: OpticalState) -> int:
    """The first field whose map is the selected one's: of the same beam and wavelength, with every
    scanner that the map is not over at the same angle. So that choosing another position of the
    scan need not work the same map out again. Cheap: it traces nothing."""
    state = evaluated_state(state)
    pair = map_scanners(state)
    if pair is None:
        return state.selected_field_index
    others = [
        number for number in range(len(scanners.scanning_mirrors(state))) if number not in pair
    ]

    def what_counts(light: AnyField) -> tuple[AnyField, list[float]]:
        angles = light.scan_angles_deg
        beam = replace(light, scan_angles_deg=(), colour=None)
        return beam, [angles[number] for number in others if number < len(angles)]

    wanted = what_counts(state.selected_field)
    return next(index for index, light in enumerate(state.fields) if what_counts(light) == wanted)


def compute_scan_map_both_ways(state: OpticalState) -> tuple[ScanMapResult, ScanMapResult | None]:
    """The map as the bench is judged, with what each cell's error is made of, and the same the other
    way: with field curvature and tilt counted if the first leaves them out, and left out if not
    (``own_focus``). None for the other where there is none: no map, or no focus to judge at. On the
    fine grid (Rob): a report has room for it."""
    traced: list[PupilWave] = []
    shown = compute_scan_map(state, GRID_SIZES[1], with_sources=True, traced=traced)
    if shown.unavailable_reason:
        return shown, None
    turned = copy.copy(state)
    turned.ignore_field_curvature = not ignores_field_curvature(evaluated_state(state))
    other = compute_scan_map(turned, GRID_SIZES[1], with_sources=True, traced=traced)
    return shown, (other if other.at_own_foci != shown.at_own_foci else None)


def compute_scan_map(
    state: OpticalState,
    points: int = GRID_SIZES[0],
    with_sources: bool = False,
    traced: list[PupilWave] | None = None,
) -> ScanMapResult:
    """The Strehl ratio and RMS wavefront error of the selected field's beam over the whole of its
    scan (see the module docstring), ``points`` by ``points`` cells: on the image plane, or on the
    evaluation plane while that is separate. The plane stays where it is, so focus it first.
    ``with_sources``: say also what each cell's error is made of (``error_sources``).
    ``traced``: an empty list, filled with the cells' waves, or those of an earlier call for the same
    bench and points, which are then not traced again (most of the time a map takes).

    Raises
    ------
    ValueError
        If ``points`` is not an odd number from 3 to ``LARGEST_GRID``: one cell is the middle.
    """
    if points not in range(3, LARGEST_GRID + 1, 2):
        raise ValueError(
            f"The map's cells each way must be an odd number from 3 to {LARGEST_GRID}, not {points}"
        )
    state = evaluated_state(state)
    light = state.selected_field
    result = ScanMapResult(
        state.selected_field_index,
        light.wavelength_nm,
        evaluation_plane=evaluation_plane_text(state),
    )
    result.unavailable_reason = scan_map_reason(state)
    pair = map_scanners(state)
    if result.unavailable_reason or pair is None:
        return result
    across, up = pair
    mirrors = scanners.scanning_mirrors(state)
    across_deg, up_deg = (
        np.linspace(-1.0, 1.0, points) * _largest_angle_deg(mirrors[number]) for number in pair
    )
    signs = field_names.axis_signs(state)  # + is the beam moving towards +x or +y
    lights = scan_grid(light, across, up, signs[across] * across_deg, signs[up] * up_deg)
    waves = traced or trace_wavefronts(state, lights, SWEEP_PUPIL_SAMPLES)
    if traced is not None and not traced:
        traced.extend(waves)
    lit = [not wave.unavailable_reason for wave in waves]
    quality = judge_waves(state, lights, waves, [_most_central(across_deg, up_deg, lit)])
    if quality.unavailable_reason:
        result.unavailable_reason = quality.unavailable_reason
        return result
    names = field_names.axis_names(state)
    result.across_name, result.up_name = names[across], names[up]
    result.across_deg, result.up_deg = across_deg, up_deg
    result.others = ", ".join(
        f"{name} at {field_names.angle_text(angle)}"
        for number, (name, angle) in enumerate(field_names.named_angles(state, light))
        if number not in pair
    )
    of_this_beam = scanners.fields_sharing(state, result.field_index, "diameter_mm") or []
    if len(of_this_beam) < len(state.fields) and isinstance(light, BeamField):
        result.beam = f"{light.diameter_mm:g} mm beam"
    shape = (points, points)
    for name in ("strehl", "strehl_bound", "rms_waves", "lit", "vignetted"):
        setattr(result, name, getattr(quality, name).reshape(shape))
    result.collimated = quality.collimated
    result.sheet = quality.sheet(state)
    result.at_own_foci = quality.at_own_foci
    if with_sources:
        result.sources = _sources(state, lights, waves, quality)
    with_strehl = np.flatnonzero(np.isfinite(quality.strehl))
    result.notes = quality.notes(state, [lights[number] for number in with_strehl], result.sheet)
    result.thin_lens_note = thin_lens_note(state, waves)
    if result.thin_lens_note:
        result.notes.insert(0, result.thin_lens_note)
    return result


def _sources(
    state: OpticalState, lights: list[AnyField], waves: list[PupilWave], quality: WaveQuality
) -> list[dict[str, float]]:
    """What each wave's error is made of (``error_sources``), where ``quality`` judged it."""
    if quality.collimated:
        waves = [wave.against_plane_wave() if wave.phase_mm.size else wave for wave in waves]
    waves = with_points(state, lights, waves)
    if quality.at_own_foci:
        waves = [
            carried(wave, float(shift_mm)) if math.isfinite(shift_mm) else wave
            for wave, shift_mm in zip(waves, quality.shift_mm)
        ]
    return [error_sources(wave) for wave in waves]


def scan_grid(
    light: AnyField, across: int, up: int, across_deg: Sequence[float], up_deg: Sequence[float]
) -> list[AnyField]:
    """A scanned field at every pair of angles of two of its scanners, row by row: the angle
    ``across`` changes first."""
    return [
        scanners.with_scan_angle(
            scanners.with_scan_angle(light, up, angle_up), across, angle_across
        )
        for angle_up in up_deg
        for angle_across in across_deg
    ]


def _most_central(across_deg: np.ndarray, up_deg: np.ndarray, lit: list[bool]) -> int:
    """The cell nearest the middle of the scan that light gets through, which decides whether
    there is an image; the middle one if none has any."""
    size = across_deg.size
    off_middle = [
        math.hypot(row - size // 2, column - size // 2)
        for row in range(up_deg.size)
        for column in range(size)
    ]
    cells = [number for number, has_light in enumerate(lit) if has_light] or range(len(lit))
    return min(cells, key=lambda number: off_middle[number])


# ---------------------------------------------------------------------- what a picture says


def cell_text(result: ScanMapResult, view: str, row: int, column: int) -> str:
    """What is written in a cell: the Strehl ratio to 2 decimals, never rounded up to the
    diffraction limit; "≈ 0" or "< 0.03" where only a bound on it is known, as
    ``strehl_bound.bound_text`` says; "–" where nothing is; the RMS wavefront error in waves; or
    "no light"."""
    if not result.lit[row, column]:
        return NO_LIGHT_TEXT
    value = float(result.values(view)[row, column])
    if view == RMS_WAVEFRONT:
        if not math.isfinite(value):
            return NO_VALUE_TEXT
        return (
            f"{value:.3f}"
            if value < 0.9995
            else f"{value:.3g}"
            if value < 999.5
            else f"{value:.0f}"
        )
    bound = float(result.strehl_bound[row, column])
    if math.isfinite(bound):
        known = bound < NOTHING_KNOWN
        return bound_text(bound).split(" (")[0] if known else NO_VALUE_TEXT
    if not math.isfinite(value):
        return NO_VALUE_TEXT
    if value < DIFFRACTION_LIMIT_STREHL <= round(value, 2):
        value = DIFFRACTION_LIMIT_STREHL - 0.01
    return f"{value:.2f}"


def is_marked(result: ScanMapResult, view: str) -> np.ndarray:
    """Which cells are diffraction limited: a Strehl ratio of at least 0.8, or the RMS wavefront
    error that stands for it, the dashed lines of the curves. NaN is not."""
    values = result.values(view)
    with np.errstate(invalid="ignore"):
        if view == STREHL:
            return values >= DIFFRACTION_LIMIT_STREHL
        return values <= DIFFRACTION_LIMIT_RMS_WAVES


def top_of_scale(result: ScanMapResult, view: str) -> float:
    """The value at the top of the colour scale, which starts at 0: always 1 for the Strehl ratio,
    so that designs can be compared by eye; for the wavefront error the largest, and at least twice
    the diffraction limit."""
    if view == STREHL:
        return 1.0
    values = result.rms_waves[np.isfinite(result.rms_waves)]
    return max(float(values.max(initial=0.0)), 2.0 * DIFFRACTION_LIMIT_RMS_WAVES)


def colour_scale(view: str) -> tuple[str, ...]:
    """The colours from 0 to the top of the scale: dark is bad and light is good in both views."""
    stops = palette.QUALITY_SCALE
    return stops if view == STREHL else stops[::-1]


def cell_colour(value: float, view: str, top: float) -> str | None:
    """A cell's colour; None for a cell with no number, which is left as bare paper."""
    if not math.isfinite(value):
        return None
    stops = colour_scale(view)
    place = min(max(value / top, 0.0), 1.0) * (len(stops) - 1)
    below = min(int(place), len(stops) - 2)
    return palette.blended(stops[below + 1], stops[below], place - below)


def ink_on(colour: str | None) -> str:
    """The lettering that reads best on a cell's colour: white or black, whichever has the
    higher contrast (at least 4.5 to 1 on any colour); the usual ink on bare paper."""
    if colour is None:
        return palette.TEXT
    luminance = palette.relative_luminance(colour)
    on_white, on_black = 1.05 / (luminance + 0.05), (luminance + 0.05) / 0.05
    return palette.ON_DARK if on_white > on_black else palette.ON_LIGHT


def title_text(result: ScanMapResult, view: str) -> str:
    """The map's title: "Strehl ratio, 920 nm", with which beam it is if there are several, and
    where other scanners stay."""
    parts = [VALUE_LABELS[view], f"{result.wavelength_nm:g} nm"]
    parts += [each for each in (result.beam, result.others) if each]
    if result.collimated:
        parts.append("against a plane wave")
    return ", ".join(parts)


def axis_label(name: str) -> str:
    """The name of one of the map's axes, e.g. "x scan angle (deg)"."""
    return f"{name} {scanners.SCAN_ANGLE_LABEL}"


def angle_ticks(angles_deg: np.ndarray) -> list[str]:
    """The cells' angles as the axis gives them, as short as they can be."""
    return [f"{angle + 0.0:.3g}" for angle in angles_deg]


def cell_position_text(result: ScanMapResult, row: int, column: int) -> str:
    """A cell's scan angles, as a field's name gives them: "x=-5.00°, y=2.50°"."""
    angles = ((result.across_name, result.across_deg[column]), (result.up_name, result.up_deg[row]))
    return ", ".join(f"{name}={field_names.angle_text(angle)}" for name, angle in angles)


def cell_value_lines(result: ScanMapResult, row: int, column: int) -> list[str]:
    """Everything known of a cell, a line each, for a hint beside the pointer."""
    if not result.lit[row, column]:
        return [NO_LIGHT_TEXT]
    strehl, rms = (cell_text(result, view, row, column) for view in VIEWS)
    lines = [f"Strehl ratio {strehl}", f"RMS wavefront {rms} waves"]
    if result.sources:
        lines += source_lines(result.sources[row * result.across_deg.size + column])
    return [*lines, CUT_TEXT] if result.vignetted[row, column] else lines
