"""The star pictures (#379): a field of stars, and the star test in and out of focus."""

from __future__ import annotations

from typing import TYPE_CHECKING

from matplotlib.figure import Figure

from raycrafter import palette
from raycrafter.core.star_field import StarFieldResult, compute_star_field
from raycrafter.core.star_test import (
    StarTestResult,
    compute_star_test,
    frame_title,
    frame_width_text,
)
from raycrafter.core.state import OpticalState

if TYPE_CHECKING:
    from raycrafter.core.eyepiece_sky import EyepieceViewResult

STAR_FIELD_FIGURE_SIZE = (6.0, 6.4)  # inches
FRAME_INCHES = 1.9  # of each frame of the star test


def draw_selected_star_field(state: OpticalState) -> Figure:
    """Compute the design's star field with its defaults, and draw it."""
    return draw_star_field(compute_star_field(state))


def draw_selected_star_test(state: OpticalState) -> Figure:
    """Compute the design's star test with its defaults, and draw it."""
    return draw_star_test(compute_star_test(state))


def star_field_title(result: StarFieldResult) -> str:
    """E.g. "Stars over 1.89°" (how they are drawn is the first note, ``drawing_note``)."""
    return f"Stars over {result.width_deg:.3g}°"


def draw_star_field(result: StarFieldResult) -> Figure:
    """The stars on the image plane, x to the right and y up (an inverted image is upside
    down), black sky; the notes below."""
    figure = Figure(figsize=STAR_FIELD_FIGURE_SIZE)
    axes = figure.add_subplot(111)
    figure.subplots_adjust(left=0.13, right=0.97, top=0.92, bottom=0.17)
    axes.tick_params(labelsize=8, colors=palette.TEXT)
    _caption(figure, result.evaluation_plane)
    if result.unavailable_reason:
        axes.set_axis_off()
        axes.set_title(result.unavailable_reason, fontsize=8.5, color=palette.TEXT, wrap=True)
        return figure
    half = result.half_width_mm
    axes.imshow(result.shown, extent=(-half, half, -half, half), interpolation="nearest")
    axes.set_title(star_field_title(result), fontsize=10, color=palette.TEXT)
    axes.set_xlabel("x (mm)", fontsize=9, color=palette.TEXT)
    axes.set_ylabel("y (mm)", fontsize=9, color=palette.TEXT)
    _notes(figure, result.notes)  # the orientation: ``figures.draw_named_plot``
    return figure


def draw_star_test(result: StarTestResult) -> Figure:
    """A row of frames for each star (on the axis, then at the selected field), from inside
    focus to outside it, each titled with its defocus and its width under it."""
    columns = max((len(row) for row in result.rows), default=1)
    rows = max(len(result.rows), 1)
    figure = Figure(figsize=(FRAME_INCHES * columns + 0.4, FRAME_INCHES * rows + 1.3))
    _caption(figure, result.evaluation_plane)
    if result.unavailable_reason:
        axes = figure.add_subplot(111)
        axes.set_axis_off()
        axes.set_title(result.unavailable_reason, fontsize=8.5, color=palette.TEXT, wrap=True)
        return figure
    grid = figure.subplots(rows, columns, squeeze=False)
    figure.subplots_adjust(left=0.06, right=0.98, top=0.82, bottom=0.14, wspace=0.08, hspace=0.35)
    figure.suptitle(
        f"Star test at {result.wavelength_nm:g} nm, about the best focus "
        f"({result.best_focus_mm:+.3f} mm from the image plane)",
        fontsize=10,
        color=palette.TEXT,
    )
    for row, angles, axes_row in zip(result.rows, result.star_angles_deg, grid):
        axes_row[0].set_ylabel(_star_name(angles), fontsize=9, color=palette.TEXT)
        for frame, axes in zip(row, axes_row):
            axes.imshow(frame.shown, cmap="gray", origin="lower", vmin=0.0, vmax=1.0)
            axes.set_xticks([])
            axes.set_yticks([])
            axes.set_title(frame_title(frame), fontsize=8, color=palette.TEXT)
            axes.set_xlabel(frame_width_text(frame), fontsize=8, color=palette.TEXT_MUTED)
    _notes(figure, result.notes)  # the orientation: ``figures.draw_named_plot``
    return figure


def draw_eyepiece_view(result: EyepieceViewResult) -> Figure:
    """The eyepiece view (#417) as the window's tab shows it: the picture, the title (target and
    seeing), the eyepiece's numbers in the top left corner and the notes under it."""
    figure = Figure(figsize=(6.4, 6.0), facecolor="black")
    axes = figure.add_axes((0.02, 0.1, 0.96, 0.82))
    axes.set_axis_off()
    if result.unavailable_reason or result.picture is None:
        axes.set_title(result.unavailable_reason, fontsize=9, color="white", wrap=True)
        return figure
    axes.imshow(result.picture.shown, interpolation="nearest")
    figure.suptitle(f"{result.target}, {result.seeing}", fontsize=10, color="white")
    axes.text(
        0.015,
        0.985,
        "\n".join(result.corner_lines()),
        transform=axes.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        color=palette.ON_DARK,
    )
    notes = [result.designation, *result.notes]
    figure.text(
        0.02, 0.01, " · ".join(n for n in notes if n), fontsize=7, color="#bbbbbb", wrap=True
    )
    return figure


def _star_name(angles_deg: tuple[float, float]) -> str:
    """ "on the axis", or the star's angle, e.g. "at 0.3°"."""
    angle_x, angle_y = angles_deg
    if angle_x == 0.0 and angle_y == 0.0:
        return "on the axis"
    if angle_x == 0.0:
        return f"at {angle_y:g}°"
    return f"at ({angle_x:g}, {angle_y:g})°"


def _caption(figure: Figure, evaluation_plane: str) -> None:
    """Say at the top that the picture is at the evaluation plane, while it is separate."""
    if evaluation_plane:
        figure.text(
            0.5,
            0.995,
            evaluation_plane,
            ha="center",
            va="top",
            fontsize=8,
            color=palette.EVALUATION_PLANE,
        )


def _notes(figure: Figure, notes: list[str]) -> None:
    text = "\n".join(note for note in notes if note)
    if text:
        figure.text(0.01, 0.005, text, fontsize=7, color=palette.TEXT_MUTED, va="bottom", wrap=True)
