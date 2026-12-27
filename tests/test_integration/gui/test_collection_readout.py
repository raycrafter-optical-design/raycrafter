"""The status bar's "Light delivered" readout (#301): shown for an object, beside the glass
readout, and worked out once changes settle."""

from __future__ import annotations

from raycrafter.core.model import OpticalModel
from tests.act508 import act508_model


def test_the_readout_shows_the_light_delivered_for_an_object_and_hides_for_plain_beams(application):
    from raycrafter.gui.main_window import MainWindow

    window = MainWindow(act508_model())
    window.show()
    window.update_slow_plots()
    readout = window.collection_readout
    assert not readout.isVisible()  # beams, no detector, nothing polarised

    window.model.set_finite_object(True)
    window.update_slow_plots()
    assert readout.isVisible()
    assert readout.text() == "Light delivered 100.0%"  # no detector or stop behind the lens
    assert readout.toolTip() == "Where the light goes"  # a brief label (#429)
    readout.click()
    dialog = readout.dialog
    assert dialog.isVisible() and "reaches the image plane" in dialog.heading.text()
    assert dialog.shares.item(1, 1).text() == "100.0%"  # counting rays only
    assert dialog.places.item(0, 0).text() == "None"

    window.model.set_detector(diameter_mm=0.001)
    window.update_slow_plots()
    assert readout.text() == "Light delivered 0.0%"
    assert dialog.places.item(0, 0).text() == "beside the detector"  # it follows the design

    window.model.set_finite_object(False)
    window.update_slow_plots()
    assert readout.text().startswith("On the detector ")  # of a beam (#592)
    assert dialog.windowTitle() == "Light on the detector"

    window.model.remove_detector()
    window.update_slow_plots()
    assert not readout.isVisible() and not dialog.isVisible()
    window.close()


def test_the_breakdown_says_which_lenses_are_only_assumed_uncoated(application):
    """#429: a lens of the catalogue has its coating named; one it does not know is marked."""
    from raycrafter.gui.main_window import MainWindow

    model = act508_model()
    model.set_finite_object(True)
    model.insert_element(model.make_lens("AC254-100-A", 400.0))
    model.insert_element(model.make_lens("AC254-100-A", 450.0))
    model.state.elements[2].part_number = "an imported lens"
    model.state.elements[2].vendor = ""
    window = MainWindow(model)
    window.show()
    window.update_slow_plots()
    dialog = window.collection_readout.dialog
    rows = [[dialog.glass.item(row, column).text() for column in range(3)] for row in range(2)]
    assert dialog.glass.rowCount() == 2  # the objective's own losses are not listed
    assert rows[0][0] == "AC254-100-A" and rows[0][1].startswith("A")
    assert rows[1][:2] == ["an imported lens", "Assumed uncoated (coating unknown)"]
    assert float(rows[1][2].rstrip("%")) > float(rows[0][2].rstrip("%"))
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
    from tests.test_integration.gui.helpers import WIDEST_MINIMUM_PX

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
    assert window.minimumSizeHint().width() <= WIDEST_MINIMUM_PX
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
    assert readout.toolTip() == "Zinter 2011 l_s 100"  # a brief label, not the details

    window.model.clear_tissue_phantom()
    window.update_slow_plots()
    assert not readout.isVisible()
    window.close()


def test_a_wide_cone_through_coated_lenses_shows_the_range_and_what_the_angles_cost(application):
    """#540: each ray's own angle at the faces; a maker's coating at an angle is a range."""
    from raycrafter.core.collection import range_text
    from raycrafter.gui.main_window import MainWindow
    from tests.test_unit.test_collection import guide_through_condensers

    model = guide_through_condensers("ACL2520U-A")._tools.model
    window = MainWindow(model)
    window.show()
    window.update_slow_plots()
    readout, dialog = window.collection_readout, window.collection_readout.dialog
    result = model.compute_collection()
    assert result.range_matters
    assert readout.text().endswith(f"({range_text(result)})")
    shares = {
        dialog.shares.item(row, 0).text(): dialog.shares.item(row, 1).text()
        for row in range(dialog.shares.rowCount())
    }
    assert shares["Range: how the coatings do at an angle is assumed"] == range_text(result)
    glass = [dialog.glass.item(row, 0).text() for row in range(dialog.glass.rowCount())]
    assert glass == ["ACL2520U-A", "ACL2520U-A", "Faces met at an angle, not head-on"]
    assert "head-on" in window.glass_readout.normal_tooltip  # the footer's is the central ray
    window.close()


def test_the_same_bench_gives_the_same_share_of_a_guides_light_everywhere(application):
    """#540: the footer, its breakdown, the report, the comparison, scripts and agents."""
    from raycrafter.api import Bench
    from raycrafter.core.plot_geometry import percent_text
    from raycrafter.gui.main_window import MainWindow
    from raycrafter.report import collection_report, comparison_metrics
    from tests.test_unit.test_collection import guide_through_condensers

    bench: Bench = guide_through_condensers()
    bench.set_source_gap(20.0)  # the first lens misses part of the guide's light
    model = bench._tools.model
    window = MainWindow(model)
    window.show()
    window.update_slow_plots()
    readout, dialog = window.collection_readout, window.collection_readout.dialog

    result = bench.light_delivered()
    assert result.wavelengths[0].collected_of_all < 0.8
    shown = percent_text(result.delivered)
    assert readout.text() == f"Light delivered {shown}"
    assert dialog.shares.item(0, 1).text() == shown
    assert dialog.heading.text().startswith(f"{shown} of the light the guide sends")
    assert dialog.places.horizontalHeaderItem(1).text() == "Of the light the guide sends"
    places = [dialog.places.item(row, 0).text() for row in range(dialog.places.rowCount())]
    assert "ACL2520U" in places
    assert collection_report.collection_tile(model.compute_collection())[0] == shown
    assert percent_text(bench._tools.get_light_delivered()["delivered"]) == shown
    metrics = comparison_metrics.design_metrics(model.state)
    assert percent_text(metrics[comparison_metrics.GUIDE_LIGHT_DELIVERED] / 100.0) == shown
    window.close()
