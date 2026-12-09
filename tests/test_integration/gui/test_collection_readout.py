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


def test_the_window_still_fits_a_small_laptop_with_both_readouts_shown(application):
    """Review of 0.0.11: the new readout sits beside the glass one in the status bar; with both
    shown, and a long status line, the window can still be made 1150 px wide."""
    from raycrafter.gui.main_window import MainWindow
    from tests.test_integration.gui.test_window import NARROW_SCREEN_PX

    window = MainWindow(act508_model())
    window.show()
    window.model.set_finite_object(True)
    window.model.set_detector(diameter_mm=0.5)
    window.model.set_tissue_phantom(
        name="A phantom with a name far too long for the bar", preset="ZINTER_2011_LS50"
    )
    window.update_slow_plots()
    assert window.collection_readout.isVisible() and window.glass_readout.isVisible()
    assert window.phantom_readout.isVisible()
    window.agent_activity.show()
    window.status_label.setText("a very long warning " * 100)
    assert window.minimumSizeHint().width() <= NARROW_SCREEN_PX
    window.close()


def test_the_phantom_line_shows_only_while_the_design_has_one(application):
    """2p_tissue_phantom #16: a read-only line naming the phantom; details in its tooltip."""
    from raycrafter.gui.main_window import MainWindow

    window = MainWindow(act508_model())
    window.show()
    window.update_slow_plots()
    readout = window.phantom_readout
    assert not readout.isVisible()

    window.model.set_finite_object(True)
    window.model.set_tissue_phantom("ZINTER_2011_LS100")
    window.model.set_emitter(depth_um=300.0)
    window.update_slow_plots()
    assert readout.isVisible() and readout.text() == "Tissue phantom: Zinter 2011 l_s 100"
    assert "scattering length 97.9 um" in readout.toolTip()
    assert "300 um deep" in readout.toolTip()
    assert "no coverslip; the light leaves the tissue into Air" in readout.toolTip()
    # The fields took the phantom's wavelength, so there is no warning of a difference.
    assert "differs from the fields'" not in readout.toolTip()

    window.model.clear_tissue_phantom()
    window.update_slow_plots()
    assert not readout.isVisible()
    window.close()
