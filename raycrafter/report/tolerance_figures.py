"""The plots of the tolerance report (#252): the design, yield curve, ranked errors, focal plane
and shim.

Each takes a ``tolerance_analyses.ToleranceResult`` (the design drawing, the design itself)
and returns a matplotlib figure in the report's style (``figures.style_axes``).
"""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure

from raycrafter import palette
from raycrafter.core.analysis import trace_fast
from raycrafter.core.return_pass import part_index
from raycrafter.core.state import OpticalState, PlacedLens
from raycrafter.core.tolerance_analyses import ToleranceResult
from raycrafter.report.figures import new_axes, style_axes
from raycrafter.report.ray_diagram_figures import draw_ray_diagram

HALF_WIDTH_SIZE = (6.6, 3.9)  # inches: a plot across half the page
HALF_WIDTH_MARGINS = dict(left=0.12, right=0.97, top=0.95, bottom=0.16)
FULL_WIDTH_IN = 13.0  # a plot across the page
RANKED_ROWS = 12  # errors drawn in the ranked plot (the table has them all)
DIFFRACTION_LIMITED_STREHL = 0.8
LEAST_HISTOGRAM_WIDTH_MM = 0.5  # of the shim's changes
COMPENSATED = palette.TANGENTIAL
REFOCUS_ONLY = palette.SAGITTAL
DESIGN = palette.AIRY


def draw_yield(result: ToleranceResult) -> Figure:
    """The share of builds whose worst Strehl ratio is at least each value."""
    figure, axes = new_axes(
        HALF_WIDTH_SIZE, HALF_WIDTH_MARGINS, "Worst Strehl ratio over the field", "Share of builds"
    )
    monte_carlo = result.monte_carlo
    assert monte_carlo is not None  # the report draws this only with a Monte Carlo
    curves = [(monte_carlo.worst_strehl, COMPENSATED, "-", "with compensators")]
    if monte_carlo.refocus_only_worst_strehl is not None:
        curves.append((monte_carlo.refocus_only_worst_strehl, REFOCUS_ONLY, "--", "refocus only"))
    lowest = DIFFRACTION_LIMITED_STREHL
    for values, colour, style, label in curves:
        ordered = np.sort(values)
        share_at_least = 1.0 - np.arange(ordered.size) / ordered.size
        axes.step(
            ordered, share_at_least * 100.0, where="post", color=colour, ls=style, label=label
        )
        lowest = min(lowest, float(np.percentile(ordered, 2)))
    design = result.nominal_compensated.worst_strehl
    axes.axvline(design, color=DESIGN, ls=":", lw=1.2, label="the design")
    axes.axvline(DIFFRACTION_LIMITED_STREHL, color=palette.FAINT, lw=1.0)
    axes.set_xlim(max(0.0, lowest - 0.02), min(1.0, max(design, lowest) + 0.02))
    axes.set_ylim(0.0, 102.0)
    axes.yaxis.set_major_formatter(lambda value, _position: f"{value:.0f}%")
    axes.legend(frameon=False, fontsize=9, loc="lower left")
    return figure


def draw_ranked(result: ToleranceResult, width_in: float = FULL_WIDTH_IN) -> Figure:
    """The costliest errors, each alone at its tolerance: the drop of the worst Strehl ratio
    with compensators and with refocus alone. With a shimmed gap an error counts by the larger
    of the two, so that those the shim takes out are shown too."""
    if result.compensator_gaps:
        rows = sorted(
            result.sensitivity, key=lambda row: min(row.strehl_change, row.refocus_only_change)
        )[:RANKED_ROWS]
    else:
        rows = result.ranked()[:RANKED_ROWS]
    figure = Figure(figsize=(width_in, 1.0 + 0.27 * max(len(rows), 3)))
    axes = figure.add_subplot(111)
    # Room for the names of the errors (about 2.8 inches), whatever the width.
    figure.subplots_adjust(
        left=2.8 / width_in, right=0.98, top=0.97, bottom=0.6 / figure.get_figheight()
    )
    style_axes(axes)
    places = np.arange(len(rows))
    height = 0.38
    axes.barh(
        places - height / 2,
        [-row.strehl_change for row in rows],
        height,
        color=COMPENSATED,
        label="with compensators",
    )
    if result.compensator_gaps:
        axes.barh(
            places + height / 2,
            [-row.refocus_only_change for row in rows],
            height,
            color=REFOCUS_ONLY,
            label="refocus only",
        )
    axes.set_yticks(
        places, [short_name(row.term.name, row.term.tolerance, row.term.error) for row in rows]
    )
    axes.invert_yaxis()
    axes.set_xlabel("Drop of the worst Strehl ratio")
    drops = [-row.strehl_change for row in rows]
    if result.compensator_gaps:
        drops += [-row.refocus_only_change for row in rows]
    # Where no error lowers the Strehl ratio, the axis is given a width of its own: from 0 to
    # the largest (negative) drop would be an empty range.
    axes.set_xlim(left=0.0, right=None if max(drops, default=0.0) > 0.0 else 0.01)
    axes.tick_params(axis="y", labelsize=8.5)
    if result.compensator_gaps:
        axes.legend(frameon=False, fontsize=9, loc="lower right")
    return figure


def draw_focal_plane(result: ToleranceResult) -> Figure:
    """Histograms of the focal plane's tilt and flatness over the simulated builds."""
    monte_carlo = result.monte_carlo
    assert monte_carlo is not None
    figure = Figure(figsize=HALF_WIDTH_SIZE)
    figure.subplots_adjust(left=0.1, right=0.97, top=0.95, bottom=0.16, wspace=0.3)
    for number, (values, label, design) in enumerate(
        (
            (monte_carlo.focal_tilt_mrad, "Tilt of the focal plane (mrad)", 0.0),
            (
                monte_carlo.focal_flatness_um,
                "Flatness once untilted (µm P-V)",
                result.nominal_compensated.focal_flatness_um,
            ),
        )
    ):
        axes = figure.add_subplot(1, 2, number + 1)
        style_axes(axes)
        finite = values[np.isfinite(values)]
        if finite.size:
            axes.hist(finite, bins=_bins(finite), color=COMPENSATED, alpha=0.85)
        if np.isfinite(design):
            axes.axvline(design, color=DESIGN, ls=":", lw=1.2)
        axes.set_xlabel(label)
        axes.set_ylabel("Builds" if number == 0 else "")
    return figure


def draw_shim(result: ToleranceResult, gap_number: int) -> Figure:
    """A histogram of how far a compensator gap was moved, over the simulated builds."""
    monte_carlo = result.monte_carlo
    assert monte_carlo is not None
    figure, axes = new_axes(
        HALF_WIDTH_SIZE,
        HALF_WIDTH_MARGINS,
        f"Change of the gap {result.gap_name(result.compensator_gaps[gap_number])} (mm)",
        "Builds",
    )
    values = monte_carlo.gap_changes_mm[:, gap_number]
    finite = values[np.isfinite(values)]
    if finite.size:
        # Builds that all end at the limit of the range would have bars too thin to be seen.
        middle = 0.5 * (finite.min() + finite.max())
        half_width = max(0.5 * np.ptp(finite), LEAST_HISTOGRAM_WIDTH_MM / 2.0)
        axes.hist(
            finite,
            bins=_bins(finite),
            range=(middle - half_width, middle + half_width),
            color=COMPENSATED,
            alpha=0.85,
        )
    axes.axvline(0.0, color=DESIGN, ls=":", lw=1.2)
    return figure


def _bins(values: np.ndarray) -> int:
    """A number of histogram bins that suits the number of builds."""
    return int(np.clip(np.sqrt(values.size) * 1.5, 8, 40))


def short_name(name: str, tolerance: float, error: str) -> str:
    """An error's label with its tolerance, e.g. "AC300-100-B: decentre x ±50 µm"."""
    return f"{name} ±{tolerance_text(tolerance, error)}"


def tolerance_text(value: float, error: str) -> str:
    """A tolerance or limit in the unit a builder uses: µm, arcminutes, % or mm."""
    if error.endswith("_mm") and error != "centre_thickness_mm" and error != "gap_mm":
        return f"{value * 1000:.0f} µm"
    if error.endswith("_deg"):
        return f"{value * 60:.1f}′"
    if error == "focal_length_percent":
        return f"{value:.2g}%"
    return f"{value:.3g} mm"


# The colours of a lens's worst holder status on the design drawing, as the report's table.
STATUS_COLOURS = {"must": "#c92a2a", "care": "#e8590c"}


def draw_design(
    state: OpticalState,
    lens_status: dict[int, str],
    shims: list[tuple[int, float]],
) -> Figure:
    """The design as the main report's ray diagram draws it, marked for the tolerance report:
    each lens named under it (red where a holder must be better than assumed, orange where it
    needs care) and each shimmed gap bracketed with how far it must be adjustable.

    Parameters
    ----------
    state : OpticalState
        The design.
    lens_status : dict
        By element index, the worst holder status of a lens: "must" or "care" (others are
        left out).
    shims : list of (int, float)
        Each shimmed gap's element index (the gap behind it) and the adjustment (± mm) that
        covers 95 % of builds (NaN if not known).
    """
    # Close in on the design, from the source plane to the image, with room below the lenses
    # for their names (two rows, so that neighbours do not run into one another).
    start, end = state.source_z, state.image_z
    margin = 0.04 * (end - start)
    tallest = max((element.outside_semi_diameter_mm for element in state.lenses), default=10.0)
    low, high = -1.75 * tallest, 1.3 * tallest
    figure = draw_ray_diagram(
        state, trace_fast(state), ranges=((start - margin, end + margin), (low, high))
    )
    axes = figure.axes[0]
    lenses = [
        (index, element)
        for index, element in enumerate(state.elements)
        if isinstance(element, PlacedLens)
    ]
    for row, (index, element) in enumerate(lenses):
        status = lens_status.get(part_index(state, index), "")  # one lens on both passes (#588)
        colour = STATUS_COLOURS.get(status, palette.TEXT)
        weight = "bold" if status else "normal"
        label_y = -tallest - (0.08 + 0.13 * (row % 2)) * (high - low)
        middle = 0.5 * (element.z + element.back_z)
        axes.plot(
            [middle, middle],
            [-element.outside_semi_diameter_mm, label_y],
            color=colour,
            linewidth=0.7,
            alpha=0.6,
            zorder=6,
        )
        axes.text(
            middle,
            label_y,
            element.name,
            color=colour,
            fontsize=9,
            fontweight=weight,
            ha="center",
            va="top",
            zorder=7,
            # The page's own colour, so that only another lens's line behind the name is hidden
            bbox={"boxstyle": "round,pad=0.15", "facecolor": palette.PAPER, "edgecolor": "none"},
        )
    for gap_index, adjustment_mm in shims:
        front, behind = state.elements[gap_index], state.elements[gap_index + 1]
        top = max(
            getattr(front, "outside_semi_diameter_mm", 0.0),
            getattr(behind, "outside_semi_diameter_mm", 0.0),
        ) + 0.05 * (high - low)
        axes.annotate(
            "",
            xy=(front.back_z, top),
            xytext=(behind.z, top),
            arrowprops=dict(arrowstyle="<->", color=STATUS_COLOURS["care"], lw=1.6),
            zorder=7,
        )
        label = "shim" if not np.isfinite(adjustment_mm) else f"shim ±{adjustment_mm:.2f} mm"
        axes.text(
            0.5 * (front.back_z + behind.z),
            top + 0.02 * (high - low),
            label,
            color=STATUS_COLOURS["care"],
            fontsize=9,
            fontweight="bold",
            ha="center",
            va="bottom",
            zorder=7,
        )
    return figure
