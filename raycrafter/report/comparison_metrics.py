"""The summary table at the top of the comparison page (stage 7 of the report redesign): the key
numbers of each design in a row, each column's difference from the first design, and the best
of each row marked. Every number is a core result for the design (the same ones the design
report's header shows, left out where the header leaves them out: the spot of a collimated
output, the spot, Strehl ratio and transmission of ideal lenses), and "best" is marked only where
one direction is plainly better (a smaller spot, a higher Strehl ratio, light delivered or
transmission); for a focal length or f-number there is none. As in the header, the spot follows a
separate evaluation plane (#283) and the Strehl ratio is the image plane's. The light delivered
(#301) is there for ideal lenses too: what rims and apertures stop is what it measures."""

from __future__ import annotations

import copy
import html
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from raycrafter.core import availability
from raycrafter.core.availability import collects_light
from raycrafter.core.collimation import compute_collimation
from raycrafter.core.cylinders import has_cylinders
from raycrafter.core.field_sweep import smallest_common_spot
from raycrafter.core.fields import chief_ray_angle_deg
from raycrafter.core.focal_bow import is_large
from raycrafter.core.model import OpticalModel
from raycrafter.core.own_focus import ignores_field_curvature, sharing_focus
from raycrafter.core.scanner_figures import ScannerFigures
from raycrafter.core.search_report import LIGHT_IN_A_MOUNT, LIGHT_INTO_THE_GUIDE, LIGHT_NAMES
from raycrafter.core.state import OpticalState
from raycrafter.core.transmission import objective_to_leave_out
from raycrafter.report.html_report import at_image_plane
from raycrafter.report.phantom_report import phantom_result, usable
from raycrafter.report.report_header import (
    airy_scale,
    ideal_lenses_only,
    lenses_without_glass,
    worst_spot,
    worst_strehl,
    worst_strehl_text,
)

LOWER, HIGHER = "lower", "higher"  # which way is better; None for neither
LIGHT_DELIVERED = "Light delivered (of that collected)"  # ``core.collection``, #301
GUIDE_LIGHT_DELIVERED = "Light delivered (of all the guide sends)"  # with a light guide (#540)
TRANSMISSION = "Glass and coating transmission (central ray)"
STREHL = "Worst Strehl ratio over the field"
BALLISTIC_COLLECTED = "Light collected (ballistic)"  # of a phantom that cannot be followed
LIGHT_COLLECTED = "Light collected"  # the light delivered, as a detector design's table calls it
# What a search worked out and a design brings with it (``comparison.SearchFigures``)
# Said where field curvature and tilt are not counted (#646)
BOW = "Bow of the focal plane at the sample"
PRACTICE = "Strehl ratio in practice"
LENGTH = "Length"
TELECENTRIC = "Telecentric to within"
WHOLE_GLASS_NOTE = (
    f"{LIGHT_COLLECTED} is the bench's figure and counts light through the whole of each lens. The "
    "search ranks by the light in a mount, which may block what lies outside a lens's stated clear "
    "aperture, so the order of the two can differ."
)
# Not rows: the range of eight builds in ten, behind the figure in practice
PRACTICE_LOW, PRACTICE_HIGH = "Strehl in practice, low", "Strehl in practice, high"
# Not a row: in a design's numbers if its transmission leaves out a microscope objective (#527).
OBJECTIVE_LEFT_OUT = "Objective not counted in the transmission"
OF_ALL_THE_GUIDE_SENDS = "Light collected, of all the guide sends"  # not a row either (#540)


@dataclass(frozen=True)
class SearchFigures:
    """What a search worked out for a design and the page shows: the figures that the search
    window's list and card give. None where it has none.

    Attributes
    ----------
    practice, low, high : float or None
        The Strehl ratio that tolerancing suggests in practice and the range of eight builds in
        ten, at the worst place and the worst of all the search's colours.
    length_mm, telecentric_deg : float or None
    colour_count : int
        How many wavelengths the search judged.
    light_percent : float or None
        Of lenses onto a detector, the light that the search ranks by.
    light_name : str
        What that is called (``search_report.LIGHT_NAMES``).
    builds, builds_set : tuple of float
        The Strehl ratio of every simulated build, and of the same ones with the scanner set.
    scanner : ScannerFigures or None
        What setting the scanner does; None without one, or in a search saved before that was known.
    wavelengths_nm : tuple of float
        The colours that the search judged.
    facts : tuple of (str, str, str)
        What else the search says of the design: a name, the figure, and what it is of.
    """

    practice: float | None = None
    low: float | None = None
    high: float | None = None
    length_mm: float | None = None
    telecentric_deg: float | None = None
    colour_count: int = 0
    light_percent: float | None = None
    light_name: str = LIGHT_IN_A_MOUNT
    builds: tuple[float, ...] = ()
    builds_set: tuple[float, ...] = ()
    scanner: ScannerFigures | None = None
    wavelengths_nm: tuple[float, ...] = ()
    facts: tuple[tuple[str, str, str], ...] = ()


def figures_from_plain(plain: dict) -> SearchFigures:
    """The figures that ``dataclasses.asdict`` was given, also once they went through JSON, which has no
    tuples."""
    kept: dict[str, Any] = {
        key: tuple(value) if isinstance(value, list) else value for key, value in plain.items()
    }
    if plain.get("scanner") is not None:
        kept["scanner"] = ScannerFigures(**plain["scanner"])
    kept["facts"] = tuple(tuple(each) for each in plain.get("facts", ()))
    return SearchFigures(**kept)


@dataclass(frozen=True)
class Metric:
    """One number of one design: its value (NaN where the design has none) and how it reads."""

    value: float
    text: str


@dataclass(frozen=True)
class MetricRow:
    """A row of the table: its name, unit, the way that is better (or None) and decimals.

    ``as_shown``: values that read alike are alike, for the best mark and the differences (the
    search's figures, which the window shows to the same decimals).
    """

    name: str
    unit: str
    better: str | None
    decimals: int
    as_shown: bool = False


ROWS = (
    MetricRow(LIGHT_IN_A_MOUNT, "%", HIGHER, 0, as_shown=True),
    MetricRow(LIGHT_INTO_THE_GUIDE, "%", HIGHER, 0, as_shown=True),
    MetricRow(LIGHT_COLLECTED, "%", HIGHER, 1),
    MetricRow(BALLISTIC_COLLECTED, "%", HIGHER, 1),
    MetricRow("Effective focal length", "mm", None, 2),
    MetricRow("Back focal length", "mm", None, 2),
    MetricRow("f-number", "", None, 2),
    MetricRow("RMS spot radius (worst field)", "µm", LOWER, 2),
    MetricRow("RMS radius over the Airy radius", "×", LOWER, 2),
    MetricRow(STREHL, "", HIGHER, 3),
    MetricRow(BOW, "\u00b5m", LOWER, 1),
    MetricRow(PRACTICE, "", HIGHER, 2, as_shown=True),
    MetricRow(LENGTH, "mm", None, 0, as_shown=True),
    MetricRow(TELECENTRIC, "\u00b0", LOWER, 1, as_shown=True),
    MetricRow(LIGHT_DELIVERED, "%", HIGHER, 1),
    MetricRow(GUIDE_LIGHT_DELIVERED, "%", HIGHER, 1),
    MetricRow(TRANSMISSION, "%", HIGHER, 1),
)
NAMES = [row.name for row in ROWS]
# What says nothing of light that leaves parallel
OF_AN_IMAGE = (
    "Effective focal length",
    "Back focal length",
    "f-number",
    "RMS spot radius (worst field)",
    "RMS radius over the Airy radius",
)


def add_search_figures(metrics: dict[str, float], found: SearchFigures) -> None:
    """Put what a search knows of a design among its numbers for the summary table."""
    pairs = (
        (PRACTICE, found.practice),
        (LENGTH, found.length_mm),
        (TELECENTRIC, found.telecentric_deg),
        (found.light_name, found.light_percent),
    )
    metrics.update({name: value for name, value in pairs if value is not None})
    if found.practice is not None and found.low is not None and found.high is not None:
        metrics[PRACTICE_LOW], metrics[PRACTICE_HIGH] = found.low, found.high


def judged_alike(states: Sequence[OpticalState]) -> tuple[list[OpticalState], str]:
    """The designs, all judged with each point at its own best focus if any of them is, as figures
    found in different ways cannot be compared (#646); and a sentence on it, "" if none is."""
    ignoring = [ignores_field_curvature(state) for state in states]
    if not any(ignoring):
        return list(states), ""
    alike = []
    for state in states:
        state = copy.copy(state)
        state.ignore_field_curvature = True
        alike.append(state)
    said = "Field curvature and tilt are not counted: each point is judged at its own best focus"
    if not all(ignoring):
        said += ", for every design here, as at least one of them is set so"
    return alike, said + "."


def design_metrics(state: OpticalState) -> dict[str, float]:
    """The table's numbers for one design, by row name; a number the design has none of is
    left out (an afocal system has no focal length, a design with no lens has nothing)."""
    if not state.focusing_elements:
        return {}
    model = OpticalModel(empty=True)
    model.state = state
    at_image = at_image_plane(model)
    fast_trace = at_image.trace_fast()
    collimation = compute_collimation(at_image.state)
    summary, f_number = availability.first_order(at_image.state, fast_trace.summary, collimation)
    values: dict[str, float] = {}
    if summary is not None and math.isfinite(summary.effective_focal_length):
        values["Effective focal length"] = summary.effective_focal_length
        values["Back focal length"] = summary.back_focal_length
    if f_number is not None and math.isfinite(f_number.f_number):
        values["f-number"] = f_number.f_number
    collection = model.compute_collection()
    if not collection.unavailable_reason:
        name = GUIDE_LIGHT_DELIVERED if collection.is_of_all_light else LIGHT_DELIVERED
        delivered = collection.delivered
        if collects_light(state):
            name = LIGHT_COLLECTED
            if collection.is_of_all_light:
                values[OF_ALL_THE_GUIDE_SENDS] = 1.0
            scattered = phantom_result(state)  # not the fields' rays, which are ballistic
            if usable(scattered):
                assert scattered is not None
                delivered = scattered.depths[0].last_share
            elif scattered is not None:
                name = BALLISTIC_COLLECTED
        values[name] = 100.0 * delivered
    collects = collects_light(state)
    if collects:  # figures of an image say nothing of it
        for name in ("Effective focal length", "Back focal length", "f-number"):
            values.pop(name, None)
    if ideal_lenses_only(state):
        return values
    spots = model.trace_at_evaluation_plane().spots
    cylinders = has_cylinders(state)
    spot = spots[worst_spot(spots, cylinders)]  # as the header's spot indicator
    if spot.has_light and not collimation.is_collimated and not collects:
        # Each field at its own best focus (#646), but not far from any, as the Strehl ratio is
        sheet = (
            at_image.compute_wavefront_vs_field().sheet if ignores_field_curvature(state) else None
        )
        if sheet is not None and not sheet.is_counted:
            radii = [
                smallest_common_spot([spots[n] for n in sharing_focus(state.fields, number)])[1]
                for number in range(len(spots))
            ]
            spot = replace(spot, rms_radius=float(np.nanmax(np.concatenate(radii))))
        values["RMS spot radius (worst field)"] = spot.rms_radius * 1000.0
        airy, _name = airy_scale(spot, cylinders)  # a cylinder's: its ring's mean radius (#477)
        if airy is not None:
            values["RMS radius over the Airy radius"] = spot.rms_radius / airy
    # With every field on the axis the sweep goes to a default angle; only the axis counts then.
    off_axis = any(chief_ray_angle_deg(state, light) != 0.0 for light in state.fields)
    worst = (
        None
        if collects
        else worst_strehl(at_image.compute_wavefront_vs_field(), math.inf if off_axis else 0.0)
    )
    if worst is not None and math.isfinite(worst[0]):
        values[STREHL] = worst[0]
        # Over the whole scan where two mirrors scan, else along the field
        over_scan = at_image.compute_scan_map().sheet
        sheet = over_scan or at_image.compute_wavefront_vs_field().sheet
        if sheet is not None and math.isfinite(sheet.at_sample_um):
            values[BOW] = sheet.at_sample_um
    if lenses_without_glass(state):
        return values
    # Without a microscope objective's own losses, as the design report has it (#429).
    objective = objective_to_leave_out(at_image.state)
    transmission = at_image.compute_transmission(objective)
    if not transmission.unavailable_reason and math.isfinite(float(transmission.total)):
        values[TRANSMISSION] = 100.0 * float(transmission.total)
        if objective or transmission.objectives_not_counted:
            values[OBJECTIVE_LEFT_OUT] = 1.0
    return values


def best_columns(row: MetricRow, values: list[float | None]) -> set[int]:
    """The columns that hold the best value of a row (ties all count); none where no direction
    is better, or fewer than two designs have a value."""
    found = [(index, value) for index, value in enumerate(values) if value is not None]
    if row.better is None or len(found) < 2:
        return set()
    pick = min if row.better == LOWER else max
    best = pick(value for _index, value in found)
    if all(value == best for _index, value in found):
        return set()  # all alike: none is better
    best = round(best, row.decimals)  # as shown: nothing is better that reads the same
    alike = {index for index, value in found if round(value, row.decimals) == best}
    return set() if len(alike) == len(found) else alike


def delta_text(row: MetricRow, value: float, reference: float) -> str:
    """The difference from the first design, e.g. "+3.20 (+4.1%)" (no percentage from zero)."""
    difference = value - reference
    text = f"{difference:+.{row.decimals}f}"
    if reference != 0.0:
        text += f" ({100.0 * difference / abs(reference):+.1f}%)"
    return text


def summary_table_html(names: list[str], metrics: list[dict[str, float]], note: str = "") -> str:
    """The summary: a row for each number some design has, a column for each design (the first
    is the reference the others' differences are from), the best of a row marked. ``note`` is
    said under the table."""
    heads = "".join(f"<th>{html.escape(name)}</th>" for name in names)
    rows = []
    for row in ROWS:
        values: list[float | None] = [each.get(row.name) for each in metrics]
        if all(value is None for value in values):
            continue
        # A worst Strehl ratio of 0 is one only known to be about 0 (#551): shown so, never best.
        about_zero = {
            index for index, value in enumerate(values) if row.name == STREHL and value == 0.0
        }
        # One best for the light: the one that the search ranks by (the other counts all the glass)
        ranked_by_search = any(name in each for each in metrics for name in LIGHT_NAMES)
        better = None if row.name == LIGHT_COLLECTED and ranked_by_search else row.better
        if row.as_shown:
            values = [None if value is None else round(value, row.decimals) for value in values]
        best = best_columns(
            replace(row, better=better),
            [None if index in about_zero else value for index, value in enumerate(values)],
        )
        cells = []
        for index, value in enumerate(values):
            if value is None:
                cells.append('<td class="none">–</td>')
                continue
            if index in about_zero:
                cells.append(f"<td><b>{html.escape(worst_strehl_text(value))}</b></td>")
                continue
            unit = f" {row.unit}" if row.unit not in ("", "\u00b0") else row.unit
            number = f"{value:.{row.decimals}f}{unit}"
            delta = ""
            first = values[0]
            if index > 0 and first is not None and 0 not in about_zero:
                delta = f'<span class="delta">{html.escape(delta_text(row, value, first))}</span>'
            mark = (
                '<span class="best-mark" title="the best of this row">best</span>'
                if index in best
                else ""
            )
            if row.name == PRACTICE and PRACTICE_LOW in metrics[index]:
                low = metrics[index][PRACTICE_LOW]  # as the list and a tolerance report have it
                delta = f'<span class="delta">9 builds in 10 reach {low:.2f}</span>' + delta
            if row.name == BOW and is_large(value):
                delta += " <small>large</small>"
            if row.name == TRANSMISSION and OBJECTIVE_LEFT_OUT in metrics[index]:
                delta += " <small>objective not counted</small>"
            if row.name == LIGHT_COLLECTED and OF_ALL_THE_GUIDE_SENDS in metrics[index]:
                delta += " <small>of all the guide sends</small>"
            cls = ' class="best"' if index in best else ""
            cells.append(f"<td{cls}><b>{html.escape(number)}</b>{mark}{delta}</td>")
        direction = {LOWER: "lower is better", HIGHER: "higher is better"}.get(better or "", "")
        hint = f" <small>{direction}</small>" if direction else ""
        rows.append(f"<tr><th>{html.escape(row.name)}{hint}</th>{''.join(cells)}</tr>")
    said = (
        "Differences are from the first design. Best is marked only where one direction is better."
    )
    notes = f'<p class="summary-note">{said}</p>'
    if any(name in each for each in metrics for name in LIGHT_NAMES):
        notes += f'<p class="summary-note">{WHOLE_GLASS_NOTE}</p>'
    if note:
        notes += f'<p class="summary-note">{html.escape(note)}</p>'
    return (
        '<div class="table-scroll"><table class="data summary">'
        f"<thead><tr><th></th>{heads}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
        f"{notes}"
    )
