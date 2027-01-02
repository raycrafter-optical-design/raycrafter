"""Regenerate the thumbnails of the SVG exporter: ``raycrafter/gui/assets/svg_thumbnails/<kind>.png``.

The dialog of File > Export > Export SVG (``raycrafter.gui.svg_export_dialog``) shows a small
illustration while the cursor is over its row. The bench is an engraved schematic. Graphs
use real example designs with simplified axes and no text. Save at twice display resolution.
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
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as DrawingPath

from raycrafter import palette
from raycrafter.core.examples import two_photon_cousa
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
SIZE_PX = 320
LINE_SCALE = 0.48
MINIMUM_LINE_WIDTH_PT = 0.55
SPOT_ZOOM = 1.22
MAPS = {
    "psf",
    "scan_map",
    "two_photon",
    "wavefront_map",
    "image_simulation",
    "grid_distortion",
    "footprint",
}
CENTRED = {"spot_diagram", "colour_spot", "detector", "footprint_diagram", "back_aperture"}
EXAMPLE_WAVELENGTHS_NM = [486.0, 587.0, 656.0]
PSF_PIXEL_UM = 0.8  # PSF_PIXELS of these show about 3 Airy radii either side of the peak
# The PSF's intensity is shown to this power: a gentler contrast than the logarithm, so the
# core stays bright and the first rings show faintly, as in a photograph of one.
PSF_GAMMA = 0.34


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


def bench_figure() -> Figure:
    """Draw an achromat with crossed engraving and a fan of five rays."""
    figure = Figure(figsize=(1, 1))
    axes = figure.add_axes([0, 0, 1, 1])
    axes.set(xlim=(0, 160), ylim=(0, 160))
    axes.axhline(80, color=palette.BORDER, lw=0.4)
    start = (40, 31)
    quad = [DrawingPath.CURVE3] * 2
    for points, codes, hatch, fill in (
        (
            [start, (13, 80), (40, 129), (63, 80), start],
            [DrawingPath.MOVETO, *quad, *quad],
            "\\" * 7,
            palette.PANEL,
        ),
        (
            [start, (59, 31), (54, 80), (59, 129), (40, 129), (63, 80), start],
            [DrawingPath.MOVETO, DrawingPath.LINETO, *quad, DrawingPath.LINETO, *quad],
            "/" * 10,
            palette.TABLE_RULE,
        ),
    ):
        path = DrawingPath(points, codes)
        engraved = PathPatch(
            path, facecolor=fill, edgecolor=palette.TOOL_HATCH, hatch=hatch, linewidth=0.5
        )
        engraved.set_hatch_linewidth(0.19)
        axes.add_patch(engraved)
        axes.add_patch(
            PathPatch(path, facecolor="none", edgecolor=palette.TOOL_INK, linewidth=0.56)
        )
    for height in (-36, -18, 0, 18, 36):
        axes.plot(
            [9, 33, 57, 140],
            [80 + height, 80 + height, 80 + height * 0.76, 80],
            color=palette.TOOL_RAY,
            lw=0.62,
        )
    axes.plot([140, 140], [49, 111], color=palette.ACCENT_DARK, lw=0.8)
    return figure


def _diffraction_colours() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "diffraction", [palette.PSF_SHADOW, palette.PSF_RING, palette.TOOL_BRASS, palette.PAPER]
    )


def psf_figure() -> Figure:
    """An Airy pattern: a narrow beam on the axis through an achromat (diffraction limited),
    with a gentle contrast so that its rings show."""
    model = OpticalModel(empty=True)
    model.add_lens("AC254-050-A", thorlabs.VENDOR_NAME)
    model.set_field_value(0, "diameter_mm", 2.0)
    model.autofocus()
    result = compute_psf(model.state, pixel_um=PSF_PIXEL_UM)
    figure = draw_psf(replace(result, intensity=result.intensity**PSF_GAMMA))
    figure.axes[0].images[0].set_cmap(_diffraction_colours())
    for line in list(figure.axes[0].lines):  # the dashed Airy circle is not part of a PSF
        line.remove()
    return figure


def two_photon_state() -> OpticalState:
    """An achromat at 920 nm, with a beam on the axis and one a little off it."""
    model = OpticalModel(empty=True)
    model.add_lens("AC254-050-B", thorlabs.VENDOR_NAME)
    model.set_field_value(0, "diameter_mm", 12.0)
    model.add_field()
    model.set_field_value(1, "angle_deg", 2.5)
    model.set_field_wavelengths([920.0])
    model.select_field(0)
    model.autofocus()
    return model.state


def two_photon_figure() -> Figure:
    """The spot of an ideal lens of high NA from the side: longer along the light."""
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(10.0))
    model.set_field_value(0, "diameter_mm", 16.0)
    model.set_field_wavelengths([920.0])
    model.autofocus()
    figure = draw_named_plot(model.state, "two_photon")
    figure.axes[0].remove()  # the picture along the light
    axes = figure.axes[0]
    for outline in list(axes.collections):
        outline.remove()
    axes.images[0].set_cmap(_diffraction_colours())
    axes.set_xlim(axes.get_ylim())  # square, the light still from above
    axes.add_patch(
        Rectangle((0, 0), 1, 1, transform=axes.transAxes, color=palette.PSF_SHADOW, zorder=-1)
    )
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
def zernike_triangle_figure() -> Figure:
    """The first ten Zernike shapes (radial orders 0 to 3) in their triangle, on one set of
    axes: the report's figure has an axes for each shape, which ``strip`` would cut to one."""
    from raycrafter.core.zernike import zernike_terms, zernike_values

    figure = Figure(figsize=(1.0, 1.0))
    axes = figure.add_axes([0.0, 0.0, 1.0, 1.0])
    line = np.linspace(-1.0, 1.0, 41)
    x, y = np.meshgrid(line, line)
    for term in zernike_terms(10):
        shape = np.ma.masked_where(x**2 + y**2 > 1.0, zernike_values(term, x, y))
        centre_x, centre_y = term.azimuthal_order * 1.1, -term.radial_order * 2.2
        largest = float(np.abs(shape).max()) or 1.0
        axes.imshow(
            shape,
            extent=(centre_x - 1, centre_x + 1, centre_y - 1, centre_y + 1),
            cmap="RdBu_r",
            vmin=-largest,
            vmax=largest,
            origin="lower",
        )
    axes.set_xlim(-4.6, 4.6)
    axes.set_ylim(-8.0, 1.2)
    return figure


OWN_DESIGN: dict[str, Callable[[], Figure]] = {
    BENCH_KIND: bench_figure,
    "psf": psf_figure,
    "two_photon": two_photon_figure,
    "two_photon_scan": lambda: draw_named_plot(two_photon_state(), "two_photon_scan"),
    "scan_map": lambda: draw_named_plot(two_photon_cousa(), "scan_map"),
    "colour_spot": colour_spot_figure,
    "vignetting": vignetting_figure,
    "zernike_triangle": zernike_triangle_figure,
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
    if kind in (BENCH_KIND, "zernike_triangle"):
        axes.set_axis_off()
        figure.set_facecolor(palette.PAPER)
        return figure
    if kind == "spot_diagram":
        _zoom_on_first_spots(axes)
        for group in axes.collections:
            group.set_color(palette.ACCENT_DARK)
    if kind == "wavefront_vs_field":
        axes.set_ylim(0, 0.25)  # resolve the three low Strehl curves of this design
    elif kind == "transmission":
        axes.set_ylim(80, 101)  # show the passband
    elif kind == "detector":
        for group in axes.collections:
            group.set_sizes([12])
    _thin(axes)
    axes.set_position([0.095, 0.095, 0.81, 0.81])
    if kind in MAPS:
        axes.set_axis_off()
    else:
        _guide_lines(axes, kind in CENTRED)
    figure.set_size_inches(1.0, 1.0)
    figure.set_facecolor(palette.PAPER)
    return figure


def _thin(axes) -> None:
    """Scale the lines and markers down to the window's look."""
    for line in axes.lines:
        line.set_linewidth(max(line.get_linewidth() * LINE_SCALE, MINIMUM_LINE_WIDTH_PT))
        line.set_markersize(line.get_markersize() * LINE_SCALE)
    for collection in axes.collections:
        sizes = collection.get_sizes() if hasattr(collection, "get_sizes") else ()
        if len(sizes):
            collection.set_sizes(sizes * LINE_SCALE**2)
        widths = collection.get_linewidths()
        if len(widths):
            collection.set_linewidths(np.asarray(widths) * LINE_SCALE)


def _guide_lines(axes, centred: bool) -> None:
    """A light ruled field with just the two axes, without tick labels."""
    axes.set_axis_on()
    axes.set_facecolor(palette.PAPER)
    axes.set(xlabel="", ylabel="")
    axes.tick_params(
        which="both",
        left=False,
        bottom=False,
        top=False,
        right=False,
        labelleft=False,
        labelbottom=False,
        labelright=False,
        labeltop=False,
    )
    axes.grid(False, which="both")
    axes.set_axisbelow(True)
    for pos in np.linspace(0, 1, 9 if centred else 6):
        for x, y in (([pos, pos], [0, 1]), ([0, 1], [pos, pos])):
            axes.plot(
                x,
                y,
                transform=axes.transAxes,
                linewidth=0.3,
                color=palette.TABLE_RULE,
                zorder=-1,
                scalex=False,
                scaley=False,
            )
    for side, spine in axes.spines.items():
        spine.set_visible(not centred and side in ("bottom", "left"))
        spine.set_linewidth(0.48)
        spine.set_color(palette.TEXT_SECONDARY)


def _zoom_on_first_spots(axes) -> None:
    """Zoom to the first group of points (one field's spots), centred on them."""
    spots = next((c.get_offsets() for c in axes.collections if len(c.get_offsets())), None)
    if spots is None:
        lines = [line for line in axes.lines if len(line.get_xdata()) > 2]
        if not lines:
            return
        spots = np.column_stack([lines[0].get_xdata(), lines[0].get_ydata()])
    spots = np.asarray(spots)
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
    separated = example_state([486.0, 656.0], (-2.0, 0.0, 2.0))
    for kind in kinds or SVG_KINDS:
        path = OUTPUT_FOLDER / f"{kind}.png"
        try:
            if kind in OWN_DESIGN:
                figure = OWN_DESIGN[kind]()
            else:
                drawn_state = one_field_state if kind == "spot_diagram" else state
                if kind in ("detector", "footprint_diagram"):
                    drawn_state = separated
                figure = draw_named_plot(drawn_state, kind)
            strip(figure, kind).savefig(path, dpi=SIZE_PX)
            print("made", path.name)
        except Exception as error:  # report it and carry on with the others
            print(f"{kind}: {type(error).__name__}: {error}")
            if not path.exists():
                fallback(path)


if __name__ == "__main__":
    main(sys.argv[1:])
