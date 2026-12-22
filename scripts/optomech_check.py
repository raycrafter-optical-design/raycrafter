"""Draw a packaged optomechanical part, to check ``make_optomech.py``'s output by eye.

Three panels show the cuts through the centre (the made-up clip of a C4W in brown);
the rest show each channel: its narrowest radius and its widest at each depth.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path as DrawnPath  # noqa: E402


def _draw_cut(axes, rings: list, colour: str) -> None:
    vertices, codes = [], []
    for points in rings:
        vertices += points + [points[0]]
        codes += [DrawnPath.MOVETO] + [DrawnPath.LINETO] * (len(points) - 1) + [DrawnPath.CLOSEPOLY]
    if vertices:
        axes.add_patch(PathPatch(DrawnPath(vertices, codes), facecolor=colour, lw=0.3))


def draw_check(record: dict, path: Path) -> None:
    """Write the drawing of one part's record to ``path`` (PNG)."""
    channels = record["channels"]
    columns = 4
    rows = 1 + (len(channels) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(4 * columns, 3.6 * rows), squeeze=False)
    for index, (name, (u, v)) in enumerate((("z", "xy"), ("y", "xz"), ("x", "yz"))):
        panel = axes[0][index]
        _draw_cut(panel, record["cuts"][name], "#99a")
        if record.get("clip"):
            _draw_cut(panel, record["clip"]["cuts"][name], "#c96")
        panel.set_aspect("equal")
        panel.autoscale()
        panel.set_title(f"{record['part_number']}: cut {name} = 0")
        panel.set_xlabel(u)
        panel.set_ylabel(v)
    axes[0][3].axis("off")
    for index, channel in enumerate(channels):
        panel = axes[1 + index // columns][index % columns]
        for run in channel["runs"]:
            depths = [run["from_mm"], run["to_mm"] + 0.2]
            panel.plot(depths, [min(run["radii_mm"])] * 2, "b-")
            panel.plot(depths, [max(run["radii_mm"])] * 2, "c-", lw=0.6)
        if channel["turn_depth_mm"] is not None:
            panel.axvline(channel["turn_depth_mm"], color="k", lw=0.5, ls=":")
        panel.set_ylim(0, 1.1 * max(max(run["radii_mm"]) for run in channel["runs"]))
        panel.set_title(
            f"{channel['entry_face']} -> {channel['exit_face']} {channel['holder']}"
            f"{' turned' if channel['turned'] else ''}: {len(channel['runs'])} runs",
            fontsize=9,
        )
    for index in range(len(channels), (rows - 1) * columns):
        axes[1 + index // columns][index % columns].axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=80)
    plt.close(figure)
