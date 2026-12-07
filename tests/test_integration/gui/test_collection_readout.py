"""The status bar's "Light delivered" readout (#301): shown for an object, beside the glass
readout, and worked out once changes settle."""

from __future__ import annotations

from raycrafter.core.model import OpticalModel
from tests.act508 import act508_model


def test_the_readout_shows_the_light_delivered_for_an_object_and_hides_for_beams(application):
    from raycrafter.gui.main_window import MainWindow

    window = MainWindow(act508_model())
    window.show()
    window.update_slow_plots()
    readout = window.collection_readout
    assert not readout.isVisible()  # beams: no emitter

    window.model.set_finite_object(True)
    window.update_slow_plots()
    assert readout.isVisible()
    assert readout.text() == "Light delivered 100.0%"  # no detector or stop behind the lens
    assert "reaches the image plane" in readout.toolTip()

    window.model.set_detector(diameter_mm=0.001)
    window.update_slow_plots()
    assert readout.text() == "Light delivered 0.0%"
    assert "beside the detector" in readout.toolTip()
    window.close()


def test_an_empty_bench_has_no_readout(application):
    from raycrafter.gui.main_window import MainWindow

    window = MainWindow(OpticalModel(empty=True))
    window.show()
    window.update_slow_plots()
    assert not window.collection_readout.isVisible()
    window.close()
