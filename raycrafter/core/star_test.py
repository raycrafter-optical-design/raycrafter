"""The star test (#379): one star, in focus and at a few steps either side, from the PSF.

A telescope maker racks a star in and out of focus: the out-of-focus discs show the
obstruction's hole, spherical aberration (the discs inside and outside focus differ), coma and
astigmatism, and the in-focus star shows the Airy pattern and the spikes of the spider vanes.
This is that picture, with diffraction: the PSF of the wavefront (``wavefront``) at planes
moved along the axis.

The star is the selected field's light as a distant scene sends it
(``image_simulation.scene_lighting``: centred, filling the aperture), at its wavelength: one
on the axis and, if the selected field is off the axis, one at its angle too (a row each). The
pupil is traced ``PUPIL_SAMPLES`` rays across, much finer than the PSF tab's grid, so that
spider vanes a few hundredths of the pupil wide block the rays they should and their spikes
show. Rays blocked by a vane or the obstruction's body carry no light. (The PSF tab weighs
vanes into its coarser grid's cells instead, ``vane_shares``, but its picture is too narrow for
the spikes.)

**Defocus.** The steps are given in waves of defocus W (peak to valley, at the rim of the
pupil against its centre) and are taken about the best focus of the star on the axis (the
plane of least RMS wavefront error, ``PupilWave.best_focus_offset_mm``), the same for every
row, as a focuser would. Moving the plane t mm along the axis adds t N to the optical path of
the wave with direction cosine N along the axis (n' times the ray's), exactly, so nothing is
traced again (as in ``PupilWave.focus_parabola``); W = t (n' - sqrt(n'^2 - NA^2)) / wavelength,
about t NA^2 / (2 wavelength). Positive t and W are behind the focus (outside focus for a
converging beam).

**The sum.** As ``PupilWave.intensity``, the PSF is the sum of each ray's plane wave, but
taken as two matrix products (a matrix Fourier transform), which needs the waves' directions to
be even across the pupil's grid: their direction cosines are fitted as straight lines along its
columns and rows (exact for a lens that obeys the sine condition). If what is left over could
shift the phase by more than ``LARGEST_DIRECTION_ERROR_WAVES`` within a frame, a note says the
picture is approximate.

Each frame is centred where the wavefront's tilt puts the light and is wide enough for the
geometric blur at its plane; the frames either side of focus by the same amount have the same
width, so that they compare. The intensity is 1 at the peak a perfect wavefront would give in
focus (as ``PsfResult``).

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from raycrafter.core import scanners
from raycrafter.core.cylinders import cylinder_reason
from raycrafter.core.evaluation_plane import evaluated_state, evaluation_plane_text
from raycrafter.core.fields import chief_ray_angle_deg, pivoted
from raycrafter.core.fold_path import image_orientation_text
from raycrafter.core.image_simulation import scene_lighting
from raycrafter.core.light_guide import light_guide_reason
from raycrafter.core.pupil_wave import PupilWave, widest_without_aliasing_mm
from raycrafter.core.state import AnyField, BeamField, OpticalState
from raycrafter.core.wavefront import no_image_reason, trace_wavefronts

PUPIL_SAMPLES = 401  # rays across the pupil: 0.5 mm apart on a 200 mm mirror
FRAME_PIXELS = 161  # along each side of a frame; odd, so that a pixel is at its centre
DEFAULT_LARGEST_DEFOCUS_WAVES = 8.0
DEFOCUS_RANGE_WAVES = (0.5, 30.0)  # of the largest step; further, the grid of rays aliases
DEFOCUS_STEPS = (-1.0, -0.5, 0.0, 0.5, 1.0)  # of the largest
IN_FOCUS_HALF_WIDTH_AIRY = 20.0  # a frame reaches at least this many Airy radii from its centre
BLUR_MARGIN = 1.2  # ... and this much beyond the geometric blur, plus BLUR_MARGIN_AIRY radii
BLUR_MARGIN_AIRY = 2.0
BLUR_PERCENTILE = 99.5  # the blur's radius holds this share of the rays
LARGEST_DIRECTION_ERROR_WAVES = 0.1
# How a frame is shown (``StarTestFrame.shown``): out of focus linearly, this percentile of its
# pixels white (the bright spot in the middle of an obstruction's shadow saturates); in focus on
# a log scale from the peak (white) down LOG_DECADES, so that the core, the rings and the vanes'
# spikes all show, each as bright against the others as it is. Five decades: at the frame's edge
# (20 Airy radii) the rings and spikes are about 1e-5 of the peak.
SHOWN_PERCENTILE = 99.5
LOG_DECADES = 5.0
NOT_AT_INFINITY_REASON = (
    "A star is at infinity, and this design images an object at a finite distance"
)
CROPPED_NOTE = (
    "Frame cropped: the defocused disc is wider than the pupil grid can show without aliasing"
)
APPROXIMATE_NOTE = (
    "Approximate: the waves' directions are not even across the pupil (up to {:.2g} waves)"
)


@dataclass
class StarTestFrame:
    """The star at one plane: its intensity on a square of the plane.

    ``intensity`` has one row for each of ``y_um`` and one column for each of ``x_um``, offsets
    from the frame's centre; 1 is the peak a perfect wavefront gives in focus.
    """

    defocus_waves: float  # W, from the best focus; + behind it
    defocus_mm: float  # t, the same, along the axis
    centre_um: tuple[float, float]  # the frame's centre from where the chief ray meets the plane
    x_um: np.ndarray
    y_um: np.ndarray
    intensity: np.ndarray

    @property
    def is_in_focus(self) -> bool:
        """True for the frame at the best focus."""
        return self.defocus_waves == 0.0

    @property
    def shown(self) -> np.ndarray:
        """The frame as it is drawn, 0 (black) to 1 (white): linear out of focus, on a log scale
        in focus (see ``SHOWN_PERCENTILE`` and ``LOG_DECADES``)."""
        if self.is_in_focus:
            white = float(self.intensity.max())
        else:
            white = float(np.percentile(self.intensity, SHOWN_PERCENTILE))
        if not white > 0.0:
            return np.zeros_like(self.intensity)
        relative = self.intensity / white
        if self.is_in_focus:
            relative = 1.0 + np.log10(np.maximum(relative, 1e-30)) / LOG_DECADES
        return np.clip(relative, 0.0, 1.0)


@dataclass
class StarTestResult:
    """The star test: a row of frames for each star, from inside focus to outside it.

    With nothing to give ``rows`` is empty and ``unavailable_reason`` says why.
    """

    wavelength_nm: float = float("nan")
    # The angles (x, y) of each row's star, in degrees.
    star_angles_deg: list[tuple[float, float]] = field(default_factory=list)
    rows: list[list[StarTestFrame]] = field(default_factory=list)
    best_focus_mm: float = float("nan")  # how far behind the image plane the steps are taken about
    largest_defocus_waves: float = DEFAULT_LARGEST_DEFOCUS_WAVES
    airy_radius_um: float = float("nan")
    numerical_aperture: float = float("nan")
    fraction_through: float = float("nan")  # of the light of the star on the axis
    notes: list[str] = field(default_factory=list)
    image_orientation: str = ""  # said if the folds make the real image a mirror image
    evaluation_plane: str = ""  # "at the evaluation plane, z = .. mm" while it is separate
    unavailable_reason: str = ""

    def summary(self) -> dict:
        """The numbers of the result, for agents and scripts (no pictures); None for none."""
        first_row = self.rows[0] if self.rows else []
        return {
            "wavelength_nm": _plain(self.wavelength_nm),
            "star_angles_deg": [list(angles) for angles in self.star_angles_deg],
            "defocus_waves": [frame.defocus_waves for frame in first_row],
            "defocus_mm": [frame.defocus_mm for frame in first_row],
            "frame_widths_um": [[float(np.ptp(frame.x_um)) for frame in row] for row in self.rows],
            "in_focus_peaks": [
                float(frame.intensity.max())
                for row in self.rows
                for frame in row
                if frame.is_in_focus
            ],
            "best_focus_mm": _plain(self.best_focus_mm),
            "airy_radius_um": _plain(self.airy_radius_um),
            "numerical_aperture": _plain(self.numerical_aperture),
            "fraction_through": _plain(self.fraction_through),
            "notes": list(self.notes),
            "image_orientation": self.image_orientation,
            "evaluation_plane": self.evaluation_plane,
            "unavailable_reason": self.unavailable_reason,
        }


def frame_title(frame: StarTestFrame) -> str:
    """What a frame is called where it is drawn, e.g. "-8 waves, inside", "in focus" (its
    scale is under it, ``frame_width_text``)."""
    if frame.is_in_focus:
        return "in focus"
    side = "inside" if frame.defocus_waves < 0.0 else "outside"
    return f"{frame.defocus_waves:+.3g} waves, {side}".replace("-", "\u2212")


def frame_width_text(frame: StarTestFrame) -> str:
    """The width of a frame, e.g. "228 um" (with a micro sign), and in focus its scale: "136 um,
    log 5 decades"."""
    width = f"{np.ptp(frame.x_um):.3g} \u00b5m"
    return f"{width}, log {LOG_DECADES:g} decades" if frame.is_in_focus else width


def star_test_reason(state: OpticalState) -> str:
    """Why there is no star test for this design ("" if there may be one): checks that need
    no trace. A collimated output is found by ``compute_star_test``."""
    reason = light_guide_reason(state, "star_test")
    if reason:
        return reason
    if not state.focusing_elements:
        return "No lens on the bench"
    if state.has_finite_object:
        return NOT_AT_INFINITY_REASON
    if scanners.has_scanners(state):
        return scanners.IMAGE_SIMULATION_REASON
    return cylinder_reason(state, "star_test")


def compute_star_test(
    state: OpticalState,
    largest_defocus_waves: float = DEFAULT_LARGEST_DEFOCUS_WAVES,
    steps: tuple[float, ...] = DEFOCUS_STEPS,
) -> StarTestResult:
    """The star test of the design, at the image plane's side (or the evaluation plane while it
    is separate). See the module docstring.

    Parameters
    ----------
    state : OpticalState
        The bench.
    largest_defocus_waves : float
        The largest step from the best focus, in waves of defocus.
    steps : tuple of float
        The planes, as fractions of ``largest_defocus_waves`` (negative inside focus).

    Raises
    ------
    ValueError
        If the largest defocus is out of ``DEFOCUS_RANGE_WAVES`` or a step is beyond it.
    """
    low, high = DEFOCUS_RANGE_WAVES
    if not low <= largest_defocus_waves <= high:
        raise ValueError(f"The largest defocus must be {low:g} to {high:g} waves")
    if not steps or any(abs(step) > 1.0 for step in steps):
        raise ValueError("The steps are fractions of the largest defocus, from -1 to 1")
    state = evaluated_state(state)
    result = StarTestResult(
        largest_defocus_waves=float(largest_defocus_waves),
        evaluation_plane=evaluation_plane_text(state),
    )
    reason = star_test_reason(state)
    if reason:
        return replace(result, unavailable_reason=reason)

    lit, notes = scene_lighting(state)
    on_axis = lit.selected_field
    assert isinstance(on_axis, BeamField)
    result.wavelength_nm = on_axis.wavelength_nm
    stars: list[AnyField] = [on_axis]
    angles_deg = [(0.0, 0.0)]  # of each star: x, y
    selected = state.selected_field
    assert isinstance(selected, BeamField)
    if chief_ray_angle_deg(state, selected) != 0.0:
        # Turned to the field's angle with the offset that keeps a pivot it has (#490), as the
        # image simulation's beams are (``swung_to_angle``).
        stars.append(
            pivoted(
                lit,
                replace(on_axis, angle_deg=selected.angle_deg, angle_x_deg=selected.angle_x_deg),
            )
        )
        angles_deg.append((float(selected.angle_x_deg), float(selected.angle_deg)))
    waves = trace_wavefronts(lit, stars, PUPIL_SAMPLES)
    reason = no_image_reason(waves[0])
    if reason:
        return replace(result, unavailable_reason=reason)
    axis_wave = waves[0]
    best_focus_mm = axis_wave.best_focus_offset_mm()
    if not np.isfinite(best_focus_mm):
        return replace(result, unavailable_reason="The star on the axis comes to no focus")

    numerical_aperture = axis_wave.numerical_aperture
    index = axis_wave.image_index
    # t for one wave of defocus: W = t (n' - sqrt(n'^2 - NA^2)) / wavelength.
    mm_per_wave = axis_wave.wavelength_mm / (index - np.sqrt(index**2 - numerical_aperture**2))
    result.best_focus_mm = float(best_focus_mm)
    result.numerical_aperture = float(numerical_aperture)
    result.airy_radius_um = 1e3 * axis_wave.airy_radius_mm
    result.fraction_through = float(axis_wave.fraction_through)
    result.image_orientation = image_orientation_text(state)
    worst_direction_error = 0.0
    for (angle_x, angle_y), wave in zip(angles_deg, waves):
        if no_image_reason(wave):
            where = f"({angle_x:g}, {angle_y:g}) deg"
            notes.append(f"No picture of the star at {where}: {no_image_reason(wave)}")
            continue
        defocus_waves = [step * largest_defocus_waves for step in steps]
        frames, error, cropped = _frames(wave, best_focus_mm, mm_per_wave, defocus_waves)
        if cropped and CROPPED_NOTE not in notes:
            notes.append(CROPPED_NOTE)
        worst_direction_error = max(worst_direction_error, error)
        result.rows.append(frames)
        result.star_angles_deg.append((angle_x, angle_y))
    if worst_direction_error > LARGEST_DIRECTION_ERROR_WAVES:
        notes.append(APPROXIMATE_NOTE.format(worst_direction_error))
    result.notes = notes
    return result


def _frames(
    wave: PupilWave, best_focus_mm: float, mm_per_wave: float, defocus_waves: list[float]
) -> tuple[list[StarTestFrame], float, bool]:
    """The frames of one star ``defocus_waves`` from the best focus (``best_focus_mm`` behind
    the image plane; ``mm_per_wave`` along the axis for each wave), the largest phase error
    (waves) the even directions of the sum could make in any of them, and whether a frame had
    to be narrower than its light (the pupil grid's spacing would alias it further out)."""
    # The frames lie on planes across the axis, moved along it; the PSF's tangent plane (#570) is
    # not theirs.
    wave = replace(wave, tangent=None)
    planes_mm = [best_focus_mm + mm_per_wave * waves for waves in defocus_waves]
    wave_number = 2.0 * np.pi / wave.wavelength_mm
    weights = wave.psf_ray_weights / wave.psf_ray_weights.sum()
    cosine_l, cosine_m = wave.psf_cosines
    cosine_n = np.sqrt(np.maximum(wave.image_index**2 - cosine_l**2 - cosine_m**2, 0.0))
    # The directions as even steps along the grid's columns (l) and rows (m).
    columns = wave.column.max() + 1
    rows = wave.row.max() + 1
    along_columns, left_l = _even_fit(cosine_l, wave.column, wave.row, columns)
    along_rows, left_m = _even_fit(cosine_m, wave.row, wave.column, rows)

    # The geometric blur at each plane, for the frame's size: each ray's own direction.
    own_n = np.sqrt(np.maximum(wave.image_index**2 - wave.cosine_l**2 - wave.cosine_m**2, 1e-30))
    landed = wave.image_mm - np.asarray(wave.chief_point_mm)
    half_widths = []
    centres = []
    phases = []
    airy_mm = wave.airy_radius_mm
    for plane_mm in planes_mm:
        phase_mm = wave.summed_phase_mm + plane_mm * cosine_n
        centre = replace(wave, wavelet_phase_mm=phase_mm).psf_centre_mm()
        spot = landed + plane_mm * np.column_stack([wave.cosine_l / own_n, wave.cosine_m / own_n])
        blur_mm = float(np.percentile(np.hypot(*(spot - centre).T), BLUR_PERCENTILE))
        half_widths.append(
            max(
                IN_FOCUS_HALF_WIDTH_AIRY * airy_mm,
                BLUR_MARGIN * blur_mm + BLUR_MARGIN_AIRY * airy_mm,
            )
        )
        centres.append(centre)
        phases.append(phase_mm)
    # Frames as far either side of focus are as wide, so that they compare.
    for number, waves_here in enumerate(defocus_waves):
        partners = [
            other
            for other, waves_there in enumerate(defocus_waves)
            if abs(waves_there) == abs(waves_here)
        ]
        half_widths[number] = max(half_widths[other] for other in partners)
    widest = widest_without_aliasing_mm(wave)

    frames = []
    worst_error = 0.0
    cropped = any(
        half_width > widest
        for half_width, waves_here in zip(half_widths, defocus_waves)
        if waves_here != 0.0
    )
    for plane_mm, waves_here, half_width, centre, phase_mm in zip(
        planes_mm, defocus_waves, half_widths, centres, phases
    ):
        half_width = min(half_width, widest)
        offsets = np.linspace(-half_width, half_width, FRAME_PIXELS)
        x_mm, y_mm = centre[0] + offsets, centre[1] + offsets
        pupil = np.zeros((rows, columns), dtype=complex)
        pupil[wave.row, wave.column] = weights * np.exp(
            1j * wave_number * (phase_mm - phase_mm.mean())
        )
        along_x = np.exp(1j * wave_number * np.outer(x_mm, along_columns))  # x by columns
        along_y = np.exp(1j * wave_number * np.outer(y_mm, along_rows))  # y by rows
        amplitude = along_y @ pupil @ along_x.T
        error = (
            np.abs(left_l).max() * np.abs(x_mm).max() + np.abs(left_m).max() * np.abs(y_mm).max()
        ) / wave.wavelength_mm
        worst_error = max(worst_error, float(error))
        frames.append(
            StarTestFrame(
                defocus_waves=float(waves_here),
                defocus_mm=float(plane_mm - best_focus_mm),
                centre_um=(1e3 * float(centre[0]), 1e3 * float(centre[1])),
                x_um=1e3 * offsets,
                y_um=1e3 * offsets,
                intensity=np.abs(amplitude) ** 2,
            )
        )
    return frames, worst_error, cropped


def _even_fit(
    cosines: np.ndarray, along: np.ndarray, across: np.ndarray, count: int
) -> tuple[np.ndarray, np.ndarray]:
    """The straight line a + b ``along`` fitted to ``cosines`` (by least squares), at each of
    ``count`` places of the grid, and what is left of the cosines off it (the part that
    changes ``across`` included)."""
    basis = np.column_stack([np.ones_like(cosines), along, across])
    coefficients = np.linalg.lstsq(basis, cosines, rcond=None)[0]
    line = coefficients[0] + coefficients[1] * np.arange(count)
    return line, cosines - line[along]


def _plain(value: float) -> float | None:
    """A number for a summary: a plain float, or None where there is none (NaN)."""
    return float(value) if np.isfinite(value) else None
