"""The light sheet's thickness along the light, shown in the PSF tab at a line focus (#439).

A cylindrical lens focusing to a line has no PSF worth drawing (``cylinder_wavefront``); the PSF
tab shows instead the sheet's full width at half maximum (solid) and at 1/e^2 (dashed) against
the distance from the image plane (``core.light_sheet``). The image plane is the green line, the
waist a dot, and the length over which the FWHM stays within sqrt(2) of the waist's is the pale
band, its limit the dotted line. The title gives the waist and the length.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt

from raycrafter import palette
from raycrafter.core.field_names import field_name, titled
from raycrafter.core.light_sheet import SQRT_2, LightSheetResult
from raycrafter.gui.style import style_plot

BAND_ALPHA = 40  # of 255: the length's band, pale behind the curves
WORKING_OPACITY = 0.35  # of the last curves while a new sheet is worked out


class LightSheetPlot(pg.PlotWidget):
    """FWHM and 1/e^2 width of a light sheet against the distance from the image plane."""

    # What a field is called in the titles; the main window puts in the name with scan angles
    # (``field_names.field_title``, #645).
    field_title = staticmethod(field_name)

    def __init__(self) -> None:
        super().__init__()
        style_plot(self, "from the image plane (mm)", "sheet thickness (µm)")
        plot = self.getPlotItem()
        band_colour = pg.mkColor(palette.TANGENTIAL)
        band_colour.setAlpha(BAND_ALPHA)
        self.length_band = pg.LinearRegionItem(
            movable=False, brush=pg.mkBrush(band_colour), pen=pg.mkPen(None)
        )
        plot.addItem(self.length_band)
        self.image_line = plot.addLine(x=0, pen=pg.mkPen(palette.IMAGE, width=2))
        self.limit_line = plot.addLine(
            y=0, pen=pg.mkPen(palette.AIRY, width=1, style=Qt.PenStyle.DotLine)
        )
        self.fwhm_curve = plot.plot(pen=pg.mkPen(palette.TANGENTIAL, width=2), name="FWHM")
        self.e2_curve = plot.plot(
            pen=pg.mkPen(palette.TANGENTIAL, width=1.2, style=Qt.PenStyle.DashLine), name="1/e²"
        )
        self.waist_dot = pg.ScatterPlotItem(size=7, brush=pg.mkBrush(palette.TANGENTIAL))
        plot.addItem(self.waist_dot)

    def show_working(self) -> None:
        """Say in the title that the sheet is being worked out (the last curves stay, dimmed)."""
        for item in (self.fwhm_curve, self.e2_curve, self.waist_dot, self.length_band):
            item.setOpacity(WORKING_OPACITY)
        self.getPlotItem().setTitle("Working out the light sheet…", size="10pt")

    def show_result(self, result: LightSheetResult) -> None:
        """Draw the sheet's widths along the light; the title says the waist and length."""
        plot = self.getPlotItem()
        for item in (self.fwhm_curve, self.e2_curve, self.waist_dot, self.length_band):
            item.setOpacity(1.0)
        self.fwhm_curve.setData(result.z_mm, result.fwhm_um, connect="finite")
        self.e2_curve.setData(result.z_mm, result.e2_width_um, connect="finite")
        self.waist_dot.setData([result.waist_z_mm], [result.waist_fwhm_um])
        self.limit_line.setValue(SQRT_2 * result.waist_fwhm_um)
        has_length = bool(np.isfinite(result.length_mm))
        self.length_band.setVisible(has_length)
        if has_length:
            self.length_band.setRegion((result.length_start_mm, result.length_end_mm))
        largest_um = float(np.nanmax(result.e2_width_um, initial=1.0))
        plot.setXRange(result.z_mm[0], result.z_mm[-1], padding=0)
        plot.setYRange(0.0, largest_um * 1.05, padding=0)
        length = f"{result.length_mm:.3g} mm long" if has_length else "longer than shown"
        plot.setTitle(
            titled(
                self.field_title(result.field_index),
                f"sheet {result.waist_fwhm_um:.3g} µm thick (FWHM), {length}",
            ),
            size="10pt",
        )
        self.setToolTip(
            "\n".join(
                [
                    f"Thin across {result.across}, NA {result.numerical_aperture:.4f}",
                    f"Waist: FWHM {result.waist_fwhm_um:.4g} µm, "
                    f"1/e² {result.waist_e2_width_um:.4g} µm, "
                    f"at {result.waist_z_mm:+.4g} mm",
                    f"Within √2 of it from {result.length_start_mm:+.4g} "
                    f"to {result.length_end_mm:+.4g} mm",
                ]
            )
        )
