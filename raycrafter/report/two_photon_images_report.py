"""The report's card "Simulated 2-photon images" (``core.two_photon_images``, #649).

Three columns, one for each simulated sample: its picture at nine points of the scan, and under it a
contour map of its brightness; then one graph, of brightness against the Strehl ratio. A click on a
picture shows it larger (``assets/enlarged.js``), and ``assets/two_photon_images.js`` reads the maps
out under the pointer.

It takes some 15 seconds, so the live report shows the card with everything but the results
(``waiting_html``) until they are there (``raycrafter.report.late_panel``).
"""

from __future__ import annotations

import base64
import html
import io
from dataclasses import replace

import numpy as np
from matplotlib.axes import Axes
from matplotlib.contour import ContourSet
from matplotlib.figure import Figure
from PIL import Image

from raycrafter import palette
from raycrafter.core import field_names
from raycrafter.core.model import OpticalModel
from raycrafter.core.scan_map import angle_ticks, axis_label, ink_on
from raycrafter.core.state import OpticalState
from raycrafter.core.two_photon_images import (
    TwoPhotonImages,
    compute_two_photon_images,
    falling_line,
    images_fingerprint,
    images_to_come,
    two_photon_images_reason,
    values_between,
)
from raycrafter.report import figures
from raycrafter.report.charts import MARKERS, Chart, Series, chart_html
from raycrafter.report.viewer_3d import json_for_script

CARD_KEY = "two_photon_images"
TITLE = "Simulated 2-photon images"
SUBTITLE = (
    "Simulated samples, {wavelength:g} nm, the same laser power everywhere &middot; each scan position "
    "at its own best focus, so field curvature and tilt do not count"
)
WAITING_TEXT = "Generating the images: this takes some 15 seconds. The rest of the page is ready."
IMAGE_WAITING, MAP_WAITING, GRAPH_WAITING = (
    f"{each} generating…" for each in ("Image", "Map", "Graph")
)
PENDING_ENDS = "<!-- late-panel ends -->"
GRAPH_HEAD = (
    '<p class="scan-images-head">Brightness against the Strehl ratio, at this design\'s scan '
    "positions</p>"
)
# A picture, in the units of its drawing
PATCH, GUTTER = 200, 12  # the page shows through the gutters: these are separate fields of view
SCALE_BARS_UM = (5.0, 10.0, 20.0, 50.0)
LONGEST_BAR_SHARE = 0.3  # of a patch's side
NO_SPOT_TEXT = "no spot here"
# The maps: inches, and the plot's place in them (left, bottom, width, height)
MAP_SIZE = (4.2, 3.9)
MAP_PLACE = (0.15, 0.13, 0.82, 0.84)
DRAWN_POINTS, HOVER_POINTS = 81, 33
CONTOUR_STEPS = (0.1, 0.05, 0.02)  # the first that gives the steepest of the maps enough lines
FEWEST_LINES = 3
LABELS_WITHIN = 0.9  # of the way from the middle to the edge
SAMPLE_COLOURS = (palette.TANGENTIAL, palette.SAGITTAL, palette.STOP)


def images_card_body(model: OpticalModel) -> str:
    """What the card shows, worked out now."""
    state = replace(model.state, evaluation_plane_separate=False)
    result = compute_two_photon_images(state)
    if result.unavailable_reason:
        return f'<p class="late-wait">{html.escape(result.unavailable_reason)}</p>'
    return images_html(result)


def late_key(model: OpticalModel) -> str:
    """What a finished card is kept under: the same while nothing that matters to it has changed
    (``images_fingerprint``); "" for a design that has none."""
    return late_key_of_state(model.state)


def late_key_of_state(state: OpticalState) -> str:
    """The same for a design's state. At the image plane, as the report has it."""
    state = replace(state, evaluation_plane_separate=False)
    return "" if two_photon_images_reason(state) else images_fingerprint(state)


def pending_html(key: str, waiting: str = "") -> str:
    """What stands in the card until it is worked out (``waiting``: ``waiting_html``);
    ``assets/late_panel.js`` asks for the rest by its key."""
    return f'<div class="late-panel" data-key="{key}">{waiting}</div>{PENDING_ENDS}'


def waiting_html(model: OpticalModel) -> str:
    """The card before its results: black pictures with their angles and scale bars, and maps and a graph
    with nothing in them, as large as they will be, so that the page does not move."""
    result = images_to_come(replace(model.state, evaluation_plane_separate=False))
    if result.unavailable_reason:
        return f'<p class="late-wait">{html.escape(result.unavailable_reason)}</p>'
    empty_map = figures.figure_to_inline_svg(_map_axes(result)[0], crop=False)
    columns = "".join(
        f'<figure class="scan-image"><figcaption>{html.escape(name)}</figcaption>'
        f'<div class="scan-picture waiting">{picture_svg(result, which, waiting=True)}</div>'
        f'<div class="brightness-map waiting">{empty_map}'
        f'<span class="late-label">{MAP_WAITING}</span></div></figure>'
        for which, name in enumerate(result.sample_names)
    )
    return (
        f'<p class="late-wait" role="status">{WAITING_TEXT}</p>'
        f'<div class="scan-images">{columns}</div>{GRAPH_HEAD}<div class="strehl-graph waiting">'
        f'{chart_html(_graph([], 0.0))}<span class="late-label">{GRAPH_WAITING}</span></div>'
    )


def images_html(result: TwoPhotonImages) -> str:
    """The pictures, the maps, the graph and what must be said with them."""
    step = contour_step(result)
    columns = "".join(
        f'<figure class="scan-image"><figcaption>{html.escape(name)}</figcaption>'
        f"{_picture_html(result, which)}{_map_html(result, which, step)}</figure>"
        for which, name in enumerate(result.sample_names)
    )
    notes = [result.thin_lens_note] if result.thin_lens_note else []
    if result.missing_reason:
        reason = result.missing_reason
        notes.append(f"No spot at some scan positions: {reason[0].lower()}{reason[1:]}.")
    return (
        f'<div class="scan-images">{columns}</div>'
        f'{GRAPH_HEAD}<div class="strehl-graph">{chart_html(brightness_chart(result))}</div>'
        f"{figures.notes_html(notes) if notes else ''}"
    )


# ------------------------------------------------------------------------ the pictures


def _picture_html(result: TwoPhotonImages, which: int) -> str:
    """A sample's nine images as a button that shows them larger."""
    name = html.escape(result.sample_names[which])
    return (
        f'<button type="button" class="scan-picture" data-title="{name}" '
        f'aria-label="{name}: show larger" title="Show larger">{picture_svg(result, which)}</button>'
    )


def picture_svg(result: TwoPhotonImages, which: int, waiting: bool = False) -> str:
    """The images at 3 x 3 scan positions, each where it lies in the scan, with its angles on it and
    one scale bar. ``waiting``: black ones, which say that they are to come."""
    pictures = result.pictures[which]
    rows, columns = pictures.shape[:2]
    pitch = PATCH + GUTTER
    wide, high = columns * pitch - GUTTER, rows * pitch - GUTTER
    parts = []
    for row in range(rows):
        for column in range(columns):
            x, y = column * pitch, (rows - 1 - row) * pitch  # + is up
            image = pictures[row, column]
            seen = np.isfinite(image).all()
            if waiting:
                parts.append(f'<rect x="{x}" y="{y}" width="{PATCH}" height="{PATCH}"/>')
            elif seen:
                parts.append(
                    f'<image x="{x}" y="{y}" width="{PATCH}" height="{PATCH}" '
                    f'href="{_png_address(image[::-1])}"/>'
                )
            else:
                parts.append(
                    f'<rect x="{x}" y="{y}" width="{PATCH}" height="{PATCH}" fill="#555"/>'
                    f'<text x="{x + PATCH / 2}" y="{y + PATCH / 2}" text-anchor="middle">'
                    f"{NO_SPOT_TEXT}</text>"
                )
            label = _position_text(result, result.picture_rows[row], result.picture_columns[column])
            parts.append(f'<text x="{x + 7}" y="{y + 19}">{html.escape(label)}</text>')
    parts.append(_scale_bar(result.picture_um[which], wide, high))
    if waiting:
        parts.append(
            f'<text x="{wide / 2}" y="{high / 2 + 7}" text-anchor="middle" '
            f'style="font-size: 21px">{IMAGE_WAITING}</text>'
        )
    title = html.escape(f"{result.sample_names[which]} at nine positions of the scan")
    return (
        f'<svg viewBox="0 0 {wide} {high}" role="img" aria-label="{title}">{"".join(parts)}</svg>'
    )


def _position_text(result: TwoPhotonImages, row: int, column: int) -> str:
    across, up = (
        field_names.angle_text(float(angles[place])).replace(".00", "")
        for angles, place in ((result.across_deg, column), (result.up_deg, row))
    )
    return f"{result.across_name}={across}, {result.up_name}={up}"


def _scale_bar(side_um: float, wide: float, high: float) -> str:
    """A bar with its length, in the bottom right corner."""
    bar_um = max(each for each in SCALE_BARS_UM if each <= LONGEST_BAR_SHARE * side_um)
    length = PATCH * bar_um / side_um
    left = wide - 10 - length
    return (
        f'<rect x="{left:.1f}" y="{high - 14}" width="{length:.1f}" height="5" fill="#fff"/>'
        f'<text x="{left + length / 2:.1f}" y="{high - 20}" text-anchor="middle">{bar_um:g} µm</text>'
    )


def _png_address(image: np.ndarray) -> str:
    """An image from 0 (black) to 1 (white) as a PNG inside an address."""
    buffer = io.BytesIO()
    Image.fromarray(np.round(255.0 * image).astype(np.uint8)).save(buffer, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


# ---------------------------------------------------------------------------- the maps


def contour_step(result: TwoPhotonImages) -> float:
    """How far apart the maps' lines are: the same in all three."""
    lowest = float(np.nanmin(result.brightness))
    for step in CONTOUR_STEPS:
        if (1.0 - lowest) / step >= FEWEST_LINES:
            return step
    return CONTOUR_STEPS[0]  # all but even: no lines are right


def draw_brightness_map(result: TwoPhotonImages, which: int, step: float) -> Figure:
    """A sample's brightness over the scan as filled contours ``step`` apart, with labelled lines; the
    dots are where it was worked out."""
    figure, axes = _map_axes(result)
    across, up = result.across_deg, result.up_deg
    values = values_between(result, result.brightness[which], DRAWN_POINTS)
    levels = step * np.arange(round(1.0 / step) + 1)
    levels[-1] = 1.0 + 1e-9  # the brightest point is inside the last band
    colours = [_colour(0.5 * (low + high)) for low, high in zip(levels, levels[1:])]
    x, y = (np.linspace(each[0], each[-1], DRAWN_POINTS) for each in (across, up))
    shown = np.ma.masked_invalid(values)
    axes.contourf(x, y, shown, levels=levels, colors=colours)
    inner = levels[1:-1]
    if np.nanmin(values) < inner[-1]:
        lines = axes.contour(
            x,
            y,
            shown,
            levels=inner,
            colors=[ink_on(_colour(each)) for each in inner],
            linewidths=0.9,
        )
        axes.clabel(
            lines,
            fmt=lambda level: f"{100.0 * level:.0f} %",
            fontsize=9,
            manual=_label_places(lines, x[-1], y[-1]),
        )
    places = np.meshgrid(across, up)
    inks = [ink_on(_colour(each)) for each in np.nan_to_num(result.brightness[which]).ravel()]
    axes.scatter(*places, s=5, c=inks, linewidths=0, clip_on=False, zorder=3)
    return figure


def _map_axes(result: TwoPhotonImages) -> tuple[Figure, Axes]:
    """A map with its angles and nothing in it."""
    figure = Figure(figsize=MAP_SIZE)
    axes = figure.add_axes(MAP_PLACE)
    figures.style_axes(axes)
    axes.grid(False)
    across, up = result.across_deg, result.up_deg
    axes.set_xlim(across[0], across[-1])
    axes.set_ylim(up[0], up[-1])
    axes.set_xticks(across, angle_ticks(across))
    axes.set_yticks(up, angle_ticks(up))
    axes.set_xlabel(axis_label(result.across_name))
    axes.set_ylabel(axis_label(result.up_name))
    return figure, axes


def _label_places(lines: ContourSet, half_x: float, half_y: float) -> list[tuple[float, float]]:
    """Where to write on the lines: twice on each, across the scan from each other and on the other
    diagonal from its neighbours', and never where the plot's edge would cut it."""
    places = []
    for number, path in enumerate(lines.get_paths()):
        points = path.vertices / (half_x, half_y)
        points = points[np.abs(points).max(axis=1, initial=0.0) < LABELS_WITHIN]
        if not len(points):
            continue
        lean = 1.0 if number % 2 else -1.0
        towards = points @ (1.0, lean) / np.maximum(np.hypot(*points.T), 1e-9)
        for which in (np.argmax(towards), np.argmin(towards)):
            places.append((points[which, 0] * half_x, points[which, 1] * half_y))
    return places


def _colour(brightness: float) -> str:
    """A brightness's colour: as the Strehl ratio's in the map of the quality over the scan."""
    stops = palette.QUALITY_SCALE
    place = min(max(brightness, 0.0), 1.0) * (len(stops) - 1)
    below = min(int(place), len(stops) - 2)
    return palette.blended(stops[below + 1], stops[below], place - below)


def _map_html(result: TwoPhotonImages, which: int, step: float) -> str:
    """A map, and the numbers its read-out needs (``assets/two_photon_images.js``)."""
    drawing = figures.figure_to_inline_svg(draw_brightness_map(result, which, step), crop=False)
    return (
        f'<div class="brightness-map">{drawing}<div class="chart-tip" hidden></div>'
        f'<script type="application/json">{json_for_script(map_dict(result, which))}</script></div>'
    )


def map_dict(result: TwoPhotonImages, which: int) -> dict:
    """What a read-out of a map needs: where the plot lies in the drawing (shares of it, from the top
    left), the angles at its sides, and the brightness (%) and Strehl ratio at even steps over it, row
    by row from the lowest angles; None where there is no spot."""
    left, bottom, width, height = MAP_PLACE

    def plain(values: np.ndarray, factor: float, digits: int) -> list[float | None]:
        between = values_between(result, values, HOVER_POINTS).ravel()
        return [None if np.isnan(each) else round(factor * float(each), digits) for each in between]

    return {
        "place": [left, 1.0 - bottom - height, width, height],
        "across": [float(result.across_deg[0]), float(result.across_deg[-1])],
        "up": [float(result.up_deg[0]), float(result.up_deg[-1])],
        "names": [result.across_name, result.up_name],
        "count": HOVER_POINTS,
        "brightness": plain(result.brightness[which], 100.0, 1),
        "strehl": plain(result.strehl, 1.0, 2),
    }


# --------------------------------------------------------------------------- the graph


def brightness_chart(result: TwoPhotonImages) -> Chart:
    """The brightness, with no light cut off, against the Strehl ratio: each sample's scan points and a
    line through them."""
    series = []
    strehl = result.strehl.ravel()
    for which, name in enumerate(result.sample_names):
        brightness = 100.0 * result.brightness_uncut[which].ravel()
        colour, marker = SAMPLE_COLOURS[which], MARKERS[which]
        line_x, line_y = falling_line(strehl, brightness)
        if line_x.size:
            series.append(Series(name, line_x, line_y, colour, silent=True))
        series.append(Series(name, strehl, brightness, colour, width=0.0, marker=marker))
    lowest = 0.1 * np.floor(10.0 * max(float(np.nanmin(strehl)) - 0.02, 0.0))
    return _graph(series, min(float(lowest), 0.9))


def _graph(series: list[Series], lowest: float) -> Chart:
    """The graph with some lines in it, from a Strehl ratio of ``lowest``."""
    return Chart(
        "Strehl ratio",
        "brightness (% of the best)",
        (lowest, 1.0),
        (0.0, 104.0),
        series,
        max_height_px=340,
        name="brightness_against_strehl",
    )
