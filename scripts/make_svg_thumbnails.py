"""Regenerate the thumbnails of the SVG exporter: ``raycrafter/gui/assets/svg_thumbnails/<kind>.png``.

The dialog of File > Export > Export SVG (``raycrafter.gui.svg_export_dialog``) shows a small
generic picture of a graph while the cursor is over its row: the graph's marks without axes,
ticks, titles or text, zoomed to the data, with lines thinned to look like the window's plots.
Each is drawn by the report's figures (``draw_named_plot``) from an example design, so they
follow the report's look. A few plots get a design of their own, which shows what they are for:
an Airy pattern for the PSF, a lens with chromatic aberration for the spots by wavelength, and a
relay that vignettes (drawn with bare axes and two words, as a falling curve alone says little).
Run it again when a plot's look changes::

    uv run python scripts/make_svg_thumbnails.py [kind ...]

With no kinds, every one of ``raycrafter.report.svg_figures.SVG_KINDS`` is made. Kinds the
example cannot draw (a failure is printed) keep their old file, or get the plain fallback picture
if there is none.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from raycrafter import palette
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import OpticalState
from raycrafter.core.wavefront_results import compute_psf
from raycrafter.lenscatalog import thorlabs
from raycrafter.report.figures import draw_named_plot
from raycrafter.report.svg_figures import BENCH_KIND, SVG_KINDS
from raycrafter.report.wavefront_figures import draw_psf

OUTPUT_FOLDER = (
    Path(__file__).resolve().parents[1] / "raycrafter" / "gui" / "assets" / "svg_thumbnails"
)
SIZE_PX = 160
# The report's lines are drawn for a figure several inches wide; here it is one inch.
LINE_SCALE = 0.4
MINIMUM_LINE_WIDTH_PT = 0.5
# The bench has no matplotlib figure of its own: the report's ray diagram shows the same thing.
DRAWN_AS = {BENCH_KIND: "ray_diagram"}
# Zoomed to the spots of one field (the first group of points drawn).
ONE_FIELD_SPOT_KINDS = ("spot_diagram",)
SPOT_ZOOM = 1.25  # the zoomed spots fill the picture this much (1 = to its edge)
# Kept with bare axes and their labels: without them the curves are just lines.
WITH_AXES_KINDS = ("vignetting",)
EXAMPLE_WAVELENGTHS_NM = [486.0, 587.0, 656.0]
PSF_PIXEL_UM = 0.8  # PSF_PIXELS of these show about 3 Airy radii either side of the peak
# The PSF's intensity is shown to this power: a gentler contrast than the logarithm, so the
# core stays bright and the first rings show faintly, as in a photograph of one.
PSF_GAMMA = 0.5


def example_state(wavelengths_nm: list[float], angles_deg: tuple[float, ...]) -> OpticalState:
    """A design that has something to show on most plots: an achromat with beams at these
    angles, these wavelengths, a detector, and its lens marked as the back aperture."""
    model = OpticalModel(empty=True)
    model.add_lens("AC254-050-A", thorlabs.VENDOR_NAME)
    model.set_field_value(0, "angle_deg", angles_deg[0])
    for angle_deg in angles_deg[1:]:
        model.add_field()
        model.set_field_value(len(model.state.fields) - 1, "angle_deg", angle_deg)
    model.set_field_wavelengths(wavelengths_nm)
    model.set_detector(shape="round", diameter_mm=5.0)
    model.set_back_aperture(0)
    model.autofocus()  # the image plane at the focus, so that spots, MTF and PSF mean something
    return model.state


def psf_figure() -> Figure:
    """An Airy pattern: a narrow beam on the axis through an achromat (diffraction limited),
    with a gentle contrast so that its rings show."""
    model = OpticalModel(empty=True)
    model.add_lens("AC254-050-A", thorlabs.VENDOR_NAME)
    model.set_field_value(0, "diameter_mm", 2.0)
    model.autofocus()
    result = compute_psf(model.state, pixel_um=PSF_PIXEL_UM)
    figure = draw_psf(replace(result, intensity=result.intensity**PSF_GAMMA))
    for line in list(figure.axes[0].lines):  # the dashed Airy circle is not part of a PSF
        line.remove()
    return figure


def colour_spot_figure() -> Figure:
    """A plano-convex singlet on the axis, focused for green: blue and red come to focus
    elsewhere, so each wavelength makes its own ring of spots."""
    model = OpticalModel(empty=True)
    model.add_lens("LA1509-A", thorlabs.VENDOR_NAME)
    model.set_field_value(0, "diameter_mm", 6.0)
    model.set_field_wavelengths(EXAMPLE_WAVELENGTHS_NM)
    model.autofocus()
    figure = draw_named_plot(model.state, "colour_spot")
    # The widest ring of spots behind, so that the smaller ones show on top of it.
    groups = [group for group in figure.axes[0].collections if len(group.get_offsets())]
    widest_mm = max(np.ptp(group.get_offsets()) for group in groups)
    for group in groups:
        group.set_zorder(3.0 - np.ptp(group.get_offsets()) / widest_mm)
    return figure


def vignetting_figure() -> Figure:
    """A relay of two achromats 100 mm apart: the light falls off past a few degrees."""
    model = OpticalModel(empty=True)
    model.add_lens("AC254-050-A", thorlabs.VENDOR_NAME)
    model.add_lens("AC254-050-A", thorlabs.VENDOR_NAME)
    model.set_gap(0, 100.0)
    model.set_field_value(0, "diameter_mm", 8.0)
    model.add_field()
    model.set_field_value(1, "angle_deg", 6.0)
    model.autofocus()
    return draw_named_plot(model.state, "vignetting")


# The kinds drawn from a design of their own.
OWN_DESIGN: dict[str, Callable[[], Figure]] = {
    "psf": psf_figure,
    "colour_spot": colour_spot_figure,
    "vignetting": vignetting_figure,
}


def strip(figure: Figure, kind: str) -> Figure:
    """Leave only the marks of the first panel of ``figure``, thinned, filling a square."""
    for extra in figure.axes[1:]:  # colour bars, second panels
        extra.remove()
    axes = figure.axes[0]
    axes.set_title("")
    for artist in [*axes.texts, *figure.texts, *figure.legends]:
        artist.remove()
    legend = axes.get_legend()
    if legend is not None:
        legend.remove()
    if kind in ONE_FIELD_SPOT_KINDS:
        _zoom_on_first_spots(axes)
    _thin(axes)
    if kind in WITH_AXES_KINDS:
        _bare_axes(axes)
        axes.set_position([0.2, 0.2, 0.75, 0.75])
    else:
        axes.set_axis_off()
        axes.set_position([0.04, 0.04, 0.92, 0.92])
    figure.set_size_inches(1.0, 1.0)
    figure.set_facecolor(palette.PAPER)
    return figure


def _thin(axes) -> None:
    """Scale the lines and markers down to the window's look."""
    for line in axes.lines:
        line.set_linewidth(max(line.get_linewidth() * LINE_SCALE, MINIMUM_LINE_WIDTH_PT))
        line.set_markersize(line.get_markersize() * LINE_SCALE)
    for collection in axes.collections:
        sizes = collection.get_sizes()
        if len(sizes):
            collection.set_sizes(sizes * LINE_SCALE**2)
        widths = collection.get_linewidths()
        if len(widths):
            collection.set_linewidths(np.asarray(widths) * LINE_SCALE)


def _bare_axes(axes) -> None:
    """The left and bottom axis lines, no ticks or grid, and short axis labels."""
    axes.grid(False)
    axes.set_xticks([])
    axes.set_yticks([])
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_linewidth(0.6)
        axes.spines[side].set_color(palette.TEXT_MUTED)
    axes.set_xlabel("field angle", fontsize=6, color=palette.TEXT_MUTED, labelpad=2)
    axes.set_ylabel("light", fontsize=6, color=palette.TEXT_MUTED, labelpad=2)


def _zoom_on_first_spots(axes) -> None:
    """Zoom to the first group of points (one field's spots), centred on them."""
    spots = next((c.get_offsets() for c in axes.collections if len(c.get_offsets())), None)
    if spots is None:
        lines = [line for line in axes.lines if len(line.get_xdata()) > 2]
        if not lines:
            return
        spots = np.column_stack([lines[0].get_xdata(), lines[0].get_ydata()])
    centre = np.median(spots, axis=0)
    half = max(np.abs(spots - centre).max() * SPOT_ZOOM, 1e-9)
    axes.set_xlim(centre[0] - half, centre[0] + half)
    axes.set_ylim(centre[1] - half, centre[1] + half)
    axes.set_aspect("equal")


def fallback(path: Path) -> None:
    """A plain paper square with a few spots, for a kind that could not be drawn."""
    figure = Figure(figsize=(1.0, 1.0), facecolor=palette.PAPER)
    axes = figure.add_axes([0.04, 0.04, 0.92, 0.92])
    generator = np.random.default_rng(1)
    axes.scatter(*generator.normal(size=(2, 60)), s=6, color=palette.TEXT_MUTED)
    axes.set_axis_off()
    figure.savefig(path, dpi=SIZE_PX)


def main(kinds: list[str]) -> None:
    """Draw the thumbnail of each of ``kinds`` (default: all) and save it."""
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    state = example_state(EXAMPLE_WAVELENGTHS_NM, (0.0, 3.0))
    # One beam of one wavelength (off the axis, so with coma), so that the spots are of one
    # field alone: the spot diagram draws each field about its own centre, on top of the others.
    one_field_state = example_state([EXAMPLE_WAVELENGTHS_NM[1]], (3.0,))
    for kind in kinds or SVG_KINDS:
        path = OUTPUT_FOLDER / f"{kind}.png"
        try:
            if kind in OWN_DESIGN:
                figure = OWN_DESIGN[kind]()
            else:
                drawn_state = one_field_state if kind in ONE_FIELD_SPOT_KINDS else state
                figure = draw_named_plot(drawn_state, DRAWN_AS.get(kind, kind))
            strip(figure, kind).savefig(path, dpi=SIZE_PX)
            print("made", path.name)
        except Exception as error:  # report it and carry on with the others
            print(f"{kind}: {type(error).__name__}: {error}")
            if not path.exists():
                fallback(path)


if __name__ == "__main__":
    main(sys.argv[1:])
