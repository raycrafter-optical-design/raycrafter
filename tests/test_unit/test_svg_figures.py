"""Tests of ``raycrafter.report.svg_figures``: SVG files of the bench and the plots (#364)."""

import xml.etree.ElementTree as ElementTree
from pathlib import Path

import numpy as np
import pytest

from raycrafter.core.focus_curves import FieldCurvatureResult
from raycrafter.report import figures
from raycrafter.report.svg_figures import (
    BENCH_KIND,
    KIND_LABELS,
    LEFT_OUT_KINDS,
    SVG_KINDS,
    svg_file_name,
    unavailable_kinds,
    write_svgs,
)
from tests.act508 import act508_model

# The dialog's pictures (``gui.svg_export_dialog.THUMBNAIL_FOLDER``), named here so as not to
# import Qt in a unit test.
THUMBNAIL_FOLDER = (
    Path(__file__).resolve().parents[2] / "raycrafter" / "gui" / "assets" / "svg_thumbnails"
)


def test_file_names_are_stem_underscore_kind():
    assert svg_file_name("paper", BENCH_KIND) == "paper_2D_bench.svg"
    assert svg_file_name("paper", "ray_fan") == "paper_ray_fan.svg"


def test_the_kinds_are_the_bench_and_the_plots_left_in_each_with_a_label_and_thumbnail():
    assert SVG_KINDS[0] == BENCH_KIND
    assert set(SVG_KINDS[1:]) == set(figures.PLOT_KINDS) - set(LEFT_OUT_KINDS)
    assert {"ray_diagram", "pupil_walk", "seidel"} <= set(LEFT_OUT_KINDS)
    assert set(KIND_LABELS) == set(SVG_KINDS)
    thumbnails = {path.stem for path in THUMBNAIL_FOLDER.glob("*.png")}
    assert thumbnails == set(SVG_KINDS)


def test_the_bench_and_a_plot_are_written_as_svg(tmp_path):
    state = act508_model().state
    written = write_svgs(state, tmp_path, "design", [BENCH_KIND, "spot_diagram"])
    assert [path.name for path in written] == ["design_2D_bench.svg", "design_spot_diagram.svg"]
    for path in written:
        assert ElementTree.parse(path).getroot().tag.endswith("svg")


def test_an_unknown_kind_writes_nothing(tmp_path):
    with pytest.raises(ValueError, match="ray_diagram"):
        write_svgs(act508_model().state, tmp_path, "x", [BENCH_KIND, "ray_diagram"])
    assert list(tmp_path.iterdir()) == []


def test_the_progress_callback_gets_each_file_name(tmp_path):
    names = []
    write_svgs(act508_model().state, tmp_path, "x", [BENCH_KIND], names.append)
    assert names == ["x_2D_bench.svg"]


def test_a_design_without_a_detector_or_back_aperture_greys_those_out():
    state = act508_model().state
    reasons = unavailable_kinds(state, {"mtf": "Why not. More words."})
    assert reasons["detector"] and reasons["back_aperture"]
    assert reasons["mtf"] == "Why not"
    assert "spot_diagram" not in reasons


def test_field_curvature_can_be_zeroed_on_its_axial_focus():
    """#443: as the window's "Zero on axial focus"."""
    curvature = FieldCurvatureResult(
        np.array([0.0, 5.0]), np.array([7.0, 6.0]), np.array([7.0, 6.5])
    )
    for zero_on_axis, origin, start, image in (
        (False, "image plane", 7.0, 0.0),
        (True, "axial focus", 0.0, -7.0),
    ):
        axes = figures.draw_field_curvature(curvature, 0.0, zero_on_axis=zero_on_axis).axes[0]
        assert axes.get_xlabel() == f"focus shift from {origin} (mm)"
        lines = {line.get_label(): line for line in axes.lines}
        assert lines["tangential"].get_xdata()[0] == pytest.approx(start)
        assert axes.lines[0].get_xdata()[0] == pytest.approx(image)  # the image plane
