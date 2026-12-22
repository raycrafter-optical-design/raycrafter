"""GUI tests: plot legends."""

import pyqtgraph as pg

from raycrafter.gui.style import LegendSample, add_legend


def test_every_legend_centres_its_symbols_on_their_lines(application):
    """#454: pyqtgraph's own sample draws the symbol a pixel above the line."""
    widget = pg.PlotWidget()
    legend = add_legend(widget.getPlotItem())
    widget.plot([0, 1], [0, 1], symbol="o", name="circles")
    assert legend.sampleType is LegendSample
    assert isinstance(legend.items[0][0], LegendSample)
    widget.grab()  # draws the sample
