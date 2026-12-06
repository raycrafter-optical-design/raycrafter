"""The field curvature plot's axis: plain micrometre label, range that follows the data (#290)."""

import numpy as np
import pytest

from raycrafter.core.focus_curves import FieldCurvatureResult
from raycrafter.core.plot_geometry import field_curvature_axis
from raycrafter.gui.analysis_panels import FieldCurvaturePanel


def curvature(tangential_mm: float, sagittal_mm: float) -> FieldCurvatureResult:
    angles = np.linspace(0.0, 10.0, 11)
    return FieldCurvatureResult(angles, tangential_mm * angles / 10.0, -sagittal_mm * angles / 10.0)


def shown(panel):
    plot = panel.getPlotItem()
    return plot.getAxis("bottom").labelText, plot.getAxis("bottom").labelUnits, plot.viewRange()[0]


def test_small_curvature_is_in_micrometres_and_fills_the_axis(application):
    panel = FieldCurvaturePanel()
    panel.show_result(curvature(0.040, 0.025), 5.0)
    label, units, (low, high) = shown(panel)
    assert label == "focus shift from image plane (um)"
    assert not panel.getPlotItem().getAxis("bottom").autoSIPrefix
    assert (low, high) == pytest.approx((-48.0, 48.0))  # 40 um plus 20%


def test_large_curvature_is_in_millimetres(application):
    panel = FieldCurvaturePanel()
    panel.show_result(curvature(2.0, 1.0), 5.0)
    label, _units, (low, high) = shown(panel)
    assert label == "focus shift from image plane (mm)"
    assert (low, high) == pytest.approx((-2.4, 2.4))


def test_perfect_system_is_not_zoomed_into_noise(application):
    panel = FieldCurvaturePanel()
    panel.show_result(curvature(1e-6, 1e-6), 5.0)
    _label, _units, (low, high) = shown(panel)
    assert (low, high) == pytest.approx((-5.0, 5.0))


def test_axis_helper_switches_unit_at_one_millimetre():
    assert field_curvature_axis(0.999)[:2] == (1000.0, "um")
    assert field_curvature_axis(1.0) == (1.0, "mm", pytest.approx(1.2))
