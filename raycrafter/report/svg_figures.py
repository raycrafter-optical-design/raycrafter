"""Writing the bench and the report's plots as SVG files, for drawing programs and papers (#364).

``write_svgs`` writes one file per chosen graph, named ``STEM_<kind>.svg``. The bench is drawn
by ``raycrafter.core.svg_export`` (the side view's own drawing, layers and no text); every other
graph is the report's matplotlib figure (``raycrafter.report.figures.draw_named_plot``).

Drawing a figure can take seconds, so the window does this in the report's worker process
(``raycrafter.report.report_process``), never in its own. This module has no Qt code.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from raycrafter.core.state import OpticalState
from raycrafter.core.svg_export import SVG_SUFFIX, save_svg
from raycrafter.report.figures import PLOT_KINDS, PlotChoices, draw_named_plot

BENCH_KIND = "2D_bench"

# Not offered: the ray diagram, as the bench drawing shows the same rays and parts (and is
# editable); plots Rob judged of little use as a picture on their own (#364); and the star
# pictures (#379), pictures of pixels with nothing for a vector drawing to add.
LEFT_OUT_KINDS = (
    "ray_diagram",
    "pupil_walk",
    "pupil_power",
    "teaching",
    "incident_angles",
    "seidel",
    "star_field",
    "star_test",
)

# Plots more often exported, listed just above the through-focus plot.
PROMOTED_KINDS = ("ray_fan", "distortion", "grid_distortion", "opd_fan")


def _svg_kinds() -> tuple[str, ...]:
    """The bench first, then the report's plots, with ``PROMOTED_KINDS`` moved up."""
    kinds = [kind for kind in PLOT_KINDS if kind not in LEFT_OUT_KINDS + PROMOTED_KINDS]
    position = kinds.index("through_focus")
    kinds[position:position] = PROMOTED_KINDS
    return (BENCH_KIND, *kinds)


# What the dialog lists, in order.
SVG_KINDS = _svg_kinds()

# The names the user sees (the window's tab titles where there is one).
KIND_LABELS = {
    BENCH_KIND: "2D bench",
    "spot_diagram": "Spot diagram",
    "detector": "Detector",
    "through_focus": "Through-focus",
    "mtf": "MTF",
    "ray_fan": "Ray fan",
    "field_curvature": "Field curvature",
    "grid_distortion": "Distortion grid",
    "distortion": "Distortion",
    "footprint": "Field of view",
    "rms_vs_field": "RMS against field",
    "vignetting": "Vignetting",
    "psf": "PSF",
    "wavefront_vs_field": "Wavefront against field",
    "colour_spot": "Spots by wavelength",
    "colour_mtf": "MTF by wavelength",
    "focal_shift": "Focus shift by wavelength",
    "image_simulation": "Image simulation",
    "back_aperture": "Back aperture",
    "footprint_diagram": "Footprints",
    "focal_rays": "Focus rays",
    "transmission": "Transmission",
    "dispersion": "Pulse dispersion",
    "wavefront_map": "Wavefront map",
    "opd_fan": "OPD fan",
    "zernike": "Zernike terms",
    "zernike_triangle": "Zernike shapes",
    "encircled_energy": "Encircled energy",
}


# Plots of the marked back aperture, which say only that there is none if no element is marked.
BACK_APERTURE_KINDS = ("back_aperture",)


def unavailable_kinds(state: OpticalState, reasons: dict[str, str]) -> dict[str, str]:
    """The graphs of ``SVG_KINDS`` that mean nothing for the design, each with a brief reason.

    ``reasons`` is ``availability.unavailable_reasons`` of the design (which traces rays, so it
    is given rather than worked out here); a graph it does not name is available, unless the
    design lacks what the graph needs: a detector, or an element marked as the back aperture.
    """
    brief = {kind: reason.split(". ")[0].rstrip(".") for kind, reason in reasons.items() if reason}
    if state.detector is None:
        brief["detector"] = "The design has no detector"
    if not any(getattr(element, "is_back_aperture", False) for element in state.elements):
        for kind in BACK_APERTURE_KINDS:
            brief[kind] = "No element is marked as the back aperture"
    return {kind: reason for kind, reason in brief.items() if kind in SVG_KINDS}


def svg_file_name(stem: str, kind: str) -> str:
    """The file's name for a graph: ``STEM_<kind>.svg``."""
    return f"{stem}_{kind}{SVG_SUFFIX}"


def write_svgs(
    state: OpticalState,
    directory: str | Path,
    stem: str,
    kinds: list[str],
    on_written: Callable[[str], None] | None = None,
    choices: PlotChoices = PlotChoices(),
) -> list[Path]:
    """Write one SVG file in ``directory`` for each of ``kinds`` (of ``SVG_KINDS``).

    Parameters
    ----------
    state : OpticalState
        The design.
    directory : str or Path
        The folder, which must exist.
    stem : str
        The start of every file name (``svg_file_name``).
    kinds : list of str
        Which graphs. An existing file of the same name is overwritten.
    on_written : callable, optional
        Called with each file's name once it is written.
    choices : PlotChoices, optional
        The window's choices that change a plot.

    Returns
    -------
    list of Path
        The files written, in the order of ``kinds``.

    Raises
    ------
    ValueError
        If a kind is not of ``SVG_KINDS``, before anything is written.
    """
    unknown = [kind for kind in kinds if kind not in SVG_KINDS]
    if unknown:
        raise ValueError(f"Unknown graph {unknown[0]!r}; choose from: {', '.join(SVG_KINDS)}")
    directory = Path(directory)
    written = []
    for kind in kinds:
        path = directory / svg_file_name(stem, kind)
        if kind == BENCH_KIND:
            save_svg(state, path)
        else:
            # A ``Figure`` made without pyplot is not kept by it, so nothing is left to close.
            draw_named_plot(state, kind, choices=choices).savefig(path, format="svg")
        written.append(path)
        if on_written is not None:
            on_written(path.name)
    return written
