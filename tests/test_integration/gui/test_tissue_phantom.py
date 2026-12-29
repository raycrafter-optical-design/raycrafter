"""GUI tests: the "Tissue phantom" light of the Field tool's panel (2p_tissue_phantom #71)."""

import math
import threading
import time

import numpy as np
import pytest
from PyQt6.QtCore import QRectF
from PyQt6.QtWidgets import QDoubleSpinBox

from raycrafter.core.field_colours import field_colours
from raycrafter.core.model import OpticalModel
from raycrafter.core.phantom_layout import Layer, PhantomLayout
from raycrafter.core.phantom_settings import CUSTOM_NAME, preset_at_wavelength
from raycrafter.core.tissue_scattering import ZINTER_2011_LS50, ZINTER_2011_LS100, Emitter
from raycrafter.gui import phantom_editor, phantom_results
from raycrafter.gui.field_controls import GUIDE_LIGHT, PHANTOM_LIGHT
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.phantom_density import PhantomJob
from raycrafter.gui.phantom_editor import DEFAULT_PRESET, PRESET_TIP
from raycrafter.gui.phantom_sketch import PhantomSketch
from raycrafter.gui.tool_palette import Tool
from tests.act508 import act508_model
from tests.test_integration.gui.helpers import NARROW_SCREEN_PX, WIDEST_MINIMUM_PX
from tests.test_unit.test_collection import relay
from tests.test_unit.test_phantom_settings import coverslip_relay


def phantom_window(application, state=None, width_px=1450):
    """A window on the relay in water (or ``state``), with the Field tool's panel showing."""
    model = OpticalModel(empty=True)
    model.state = relay(source_medium="WATER") if state is None else state
    model.clear_undo_history()
    window = MainWindow(model)
    window.resize(width_px, 800)
    window.show()
    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    application.processEvents()
    return window, window.phantom_editor


def choose_light(window, kind):
    """Choose from the Light drop-down: False beams, True object points, PHANTOM_LIGHT."""
    box = window.field_editor.light_kind_box
    box.setCurrentIndex(box.findData(kind))


def settle(window, application):
    """Let the edit's recompute and the slow path run, as the window does after a change."""
    window.recompute_and_redraw()
    window.update_slow_plots()
    application.processEvents()


def test_the_light_drop_down_offers_the_tissue_phantom_and_starts_without_one(application):
    window, editor = phantom_window(application)
    light_box = window.field_editor.light_kind_box
    assert window.bottom_right.currentWidget() is window.editor_scroll
    kinds = [light_box.itemData(i) for i in range(light_box.count())]
    assert kinds == [False, True, GUIDE_LIGHT, PHANTOM_LIGHT]  # #330 put the light guide in
    assert "(beta)" in light_box.itemText(kinds.index(PHANTOM_LIGHT))
    assert window.model.state.tissue_phantom is None
    assert not editor.isVisible()  # the fields' values show, not the phantom's
    assert not editor.warnings_label.isVisible()
    window.close()


def test_choosing_the_phantom_sets_the_preset_and_undo_takes_it_away(application):
    window, editor = phantom_window(application)
    light_box = window.field_editor.light_kind_box
    choose_light(window, PHANTOM_LIGHT)
    settle(window, application)
    assert window.model.state.tissue_phantom == ZINTER_2011_LS100
    assert window.model.state.has_finite_object  # the phantom's light needs object points
    assert editor.isVisible() and light_box.currentData() == PHANTOM_LIGHT
    assert window.model.has_unsaved_changes()

    window.undo()
    settle(window, application)
    assert window.model.state.tissue_phantom is None
    assert light_box.currentData() is True and not editor.isVisible()  # the relay's object points
    window.redo()
    settle(window, application)
    assert window.model.state.tissue_phantom == ZINTER_2011_LS100
    assert light_box.currentData() == PHANTOM_LIGHT

    choose_light(window, True)  # object points: the phantom goes, the fields stay
    settle(window, application)
    assert window.model.state.tissue_phantom is None and window.model.state.has_finite_object
    assert not editor.isVisible()
    window.close()


def test_choosing_the_phantom_from_beams_makes_object_points_in_one_undo_step(application):
    model = act508_model()  # beams
    window = MainWindow(model)
    window.show()
    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    light_box = window.field_editor.light_kind_box
    assert light_box.currentData() is False and not model.state.has_finite_object
    choose_light(window, PHANTOM_LIGHT)
    settle(window, application)
    assert model.state.tissue_phantom is not None and model.state.has_finite_object

    choose_light(window, False)  # beams again: the phantom goes
    settle(window, application)
    assert model.state.tissue_phantom is None and not model.state.has_finite_object

    window.undo()  # back to the phantom, in one step
    settle(window, application)
    assert model.state.tissue_phantom is not None and model.state.has_finite_object
    window.undo()  # and to the beams the design began with
    settle(window, application)
    assert model.state.tissue_phantom is None and not model.state.has_finite_object
    assert light_box.currentData() is False
    window.close()


def test_values_go_through_the_model_and_zero_length_is_none(application):
    window, editor = phantom_window(application)
    choose_light(window, PHANTOM_LIGHT)
    settle(window, application)
    editor.phantom_boxes["scattering_length_um"].setValue(60.0)
    settle(window, application)
    phantom = window.model.state.tissue_phantom
    assert phantom.scattering_length_um == 60.0 and phantom.name == CUSTOM_NAME
    assert editor.preset_box.currentText() == CUSTOM_NAME

    editor.phantom_boxes["absorption_length_um"].setValue(500.0)
    editor.phantom_boxes["absorption_length_um"].setValue(0.0)
    assert math.isinf(window.model.state.tissue_phantom.absorption_length_um)
    assert editor.phantom_boxes["absorption_length_um"].text() == "none"

    # A preset chosen replaces the custom values; the custom row goes.
    editor.preset_box.setCurrentIndex(editor.preset_box.findData("ZINTER_2011_LS50"))
    settle(window, application)
    assert window.model.state.tissue_phantom == ZINTER_2011_LS50
    assert editor.preset_box.findData("") < 0
    assert editor.preset_box.toolTip() == PRESET_TIP  # not the custom phantom's name

    window.undo()  # back to the custom phantom, one step
    application.processEvents()
    assert math.isinf(window.model.state.tissue_phantom.absorption_length_um)
    window.close()


def test_disc_follows_the_bench_ray_colour(application):
    window, editor = phantom_window(application)
    choose_light(window, PHANTOM_LIGHT)
    for wavelength_nm in (555, 650):
        editor.phantom_boxes["wavelength_nm"].setValue(wavelength_nm)
        settle(window, application)
        sketch = editor.sketch
        image = sketch.grab().toImage()
        disc = sketch.shape_boxes[-1]
        # Sample below the highlight, in physical pixels on a Retina screen.
        scale = image.devicePixelRatio()
        pixel = image.pixelColor(
            int(disc.center().x() * scale), int((disc.center().y() + 1) * scale)
        )
        assert pixel.name() == field_colours(window.model.state)[0].lower()
    window.close()


def test_a_new_wavelength_scales_a_presets_scattering(application):
    """#362: as ``set_tissue_phantom(preset, wavelength_nm=...)`` does for scripts, and again
    from an already scaled preset; a phantom with a value of its own only records it."""
    window, editor = phantom_window(application)
    choose_light(window, PHANTOM_LIGHT)
    box = editor.phantom_boxes["wavelength_nm"]
    model = window.model

    for wavelength_nm in (920.0, 800.0):
        box.setValue(wavelength_nm)
        expected = preset_at_wavelength(DEFAULT_PRESET, wavelength_nm)
        assert model.state.tissue_phantom == expected

    model.set_tissue_phantom(anisotropy_g=0.5)
    editor.refresh()
    length_um = model.state.tissue_phantom.scattering_length_um
    box.setValue(700.0)
    assert model.state.tissue_phantom.wavelength_nm == 700.0
    assert model.state.tissue_phantom.scattering_length_um == length_um
    window.close()


def test_the_emitter_is_set_and_a_refused_value_is_reported(application):
    window, editor = phantom_window(application)
    choose_light(window, PHANTOM_LIGHT)
    settle(window, application)
    assert editor.size_label.text() == "Radius"  # the default disc
    editor.shape_box.setCurrentIndex(editor.shape_box.findData("box"))
    assert window.model.state.emitter.shape == "box"
    assert editor.size_label.text() == "Size (µm)" and editor.size_x_box.isVisible()
    editor.size_x_box.setValue(120.0)
    editor.emitter_boxes["depth_um"].setValue(250.0)
    emitter = window.model.state.emitter
    assert (emitter.size_x_um, emitter.depth_um) == (120.0, 250.0)

    # Deeper than the phantom's 10 mm box: refused, the box shows the design's value again.
    editor.emitter_boxes["depth_um"].setValue(10000.0)
    assert window.model.state.emitter.depth_um == 250.0
    assert editor.emitter_boxes["depth_um"].value() == 250.0
    assert "does not fit" in window.statusBar().currentMessage()
    window.close()


# A warning as long as the phantom's longest: the editor shows whatever ``phantom_warnings``
# says, and since the fields take the phantom's wavelength (261209) a plain design has none.
LONG_WARNING = (
    "The phantom's light cannot be followed through this design yet: the source gap holds the "
    "tissue with no coverslip on the source plane, so nothing says what is above the tissue"
)


@pytest.fixture
def a_warning(monkeypatch):
    """The phantom editor finds one long warning for any design."""
    monkeypatch.setattr(phantom_editor, "phantom_warnings", lambda state: [LONG_WARNING])


def test_each_warning_is_shown_whole_and_wrapped(application, a_warning):
    window, editor = phantom_window(application, state=relay())
    choose_light(window, PHANTOM_LIGHT)
    settle(window, application)
    warnings = phantom_editor.phantom_warnings(window.model.state)
    assert len(warnings) == 1
    assert editor.warnings_label.isVisible()
    assert all(warning in editor.warnings_label.text() for warning in warnings)
    assert editor.warnings_label.wordWrap()
    assert editor.warnings_label.toolTip() == ""
    window.close()


def test_many_long_warnings_scroll_instead_of_growing_the_panel(application, monkeypatch):
    many = [f"Warning {number}: {LONG_WARNING}" for number in range(12)]
    monkeypatch.setattr(phantom_editor, "phantom_warnings", lambda state: many)
    window, editor = phantom_window(application, state=relay())
    choose_light(window, PHANTOM_LIGHT)
    settle(window, application)
    area = editor.warnings_area
    assert all(warning in editor.warnings_label.text() for warning in many)
    cap = phantom_editor.MAX_WARNING_LINES * editor.warnings_label.fontMetrics().lineSpacing()
    assert area.height() <= cap + 4
    assert area.verticalScrollBar().maximum() > 0
    window.close()


def test_the_sketch_shows_the_coverslip_or_its_absence(application):
    window, editor = phantom_window(application, state=coverslip_relay())
    choose_light(window, PHANTOM_LIGHT)
    settle(window, application)
    sketch = editor.sketch
    assert sketch.layout_above.coverslip and sketch.layout_above.coverslip_thickness_mm > 0
    assert window.model.state.source_medium != "air"  # the tissue fills the gap under it
    choose_light(window, True)  # object points: puts the air back, and says so
    assert window.model.state.source_medium == "air"
    assert "again" in window.statusBar().currentMessage()
    window.close()

    window, editor = phantom_window(application)
    choose_light(window, PHANTOM_LIGHT)
    settle(window, application)
    assert editor.sketch.layout_above.coverslip == ""
    assert editor.sketch.layout_above.above == "Water"
    window.close()


def test_a_script_change_shows_once_changes_settle(application):
    window, editor = phantom_window(application)
    window.model.set_tissue_phantom("ZINTER_2011_LS50")
    window.model.set_emitter(depth_um=123.0)
    window.request_update()
    settle(window, application)
    assert window.field_editor.light_kind_box.currentData() == PHANTOM_LIGHT
    assert editor.emitter_boxes["depth_um"].value() == 123.0
    assert editor.preset_box.currentData() == "ZINTER_2011_LS50"
    window.close()


def test_the_phantom_page_fits_a_small_laptop_with_nothing_clipped(application, a_warning):
    """At 1150 px, with warnings shown, the window is no wider, every box is whole inside the
    panel, and the sketch's labels stay inside it and clear of each other."""
    window, editor = phantom_window(application, state=relay(), width_px=NARROW_SCREEN_PX)
    choose_light(window, PHANTOM_LIGHT)
    window.model.set_emitter("box", size_x_um=1000.0, size_y_um=500.0, depth_um=300.0)
    window.request_update()
    settle(window, application)
    assert editor.warnings_label.isVisible()
    assert window.minimumSizeHint().width() <= WIDEST_MINIMUM_PX
    assert window.width() == NARROW_SCREEN_PX

    panel = QRectF(editor.rect())
    boxes = [editor.preset_box, *editor.phantom_boxes.values(), editor.shape_box]
    boxes += [editor.size_x_box, editor.size_y_box, *editor.emitter_boxes.values()]
    for box in boxes:
        corner = box.mapTo(editor, box.rect().topLeft())
        placed = QRectF(corner.x(), corner.y(), box.width(), box.height())
        assert panel.contains(placed), box.toolTip()
        if isinstance(box, QDoubleSpinBox):  # its value is not cut off
            text_px = box.fontMetrics().horizontalAdvance(box.text())
            assert box.lineEdit().width() >= text_px, box.text()

    sketch = editor.sketch
    sketch.grab()  # paints, which records where each label went
    _check_sketch_labels(sketch)
    window.close()


def _check_sketch_labels(sketch):
    area = QRectF(sketch.rect()).adjusted(-3, -1, 3, 1)  # the labels' recorded margin
    labels = sketch.label_boxes
    assert len(labels) >= 9
    assert all(area.contains(box) for box in labels)
    shrunk = [box.adjusted(3, 1, -3, -1) for box in labels]
    for first in range(len(shrunk)):
        for second in range(first + 1, len(shrunk)):
            assert not shrunk[first].intersects(shrunk[second])


@pytest.mark.parametrize("shape", ["disc", "box", "pencil"])
@pytest.mark.parametrize("depth", [0, 200, 10000])
def test_sketch_labels_fit_with_extra_layers_at_minimum_height(application, shape, depth):
    sketch = PhantomSketch()
    sketch.resize(165, 200)
    layout = PhantomLayout(
        coverslip="Slide",
        coverslip_thickness_mm=0.17,
        coverslip_material="BK7",
        above_medium="air",
        above="Air",
        gap_mm=71,
        objective="ACT508-200-A",
        between=(Layer("Filter", "", 2), Layer("Air", "air", 1)),
    )
    sketch.show_phantom(ZINTER_2011_LS100, Emitter(shape=shape, depth_um=depth), layout, True)
    sketch.grab()
    _check_sketch_labels(sketch)
    sketch.close()


def test_values_a_script_sets_outside_the_boxes_usual_range_are_shown_as_they_are(application):
    window, editor = phantom_window(application)
    window.model.set_tissue_phantom(
        "ZINTER_2011_LS50", refractive_index=3.5, scattering_length_um=0.004
    )
    # Above the box's usual 20000 nm, inside the range scripts may set (fields.WAVELENGTH_RANGE_NM)
    window.model.set_tissue_phantom(wavelength_nm=22000.0)  # with a preset it would be scaled (#37)
    window.model.set_emitter(radius_um=0.05, depth_um=12.3456)
    window.request_update()
    settle(window, application)
    boxes = editor.phantom_boxes
    assert boxes["refractive_index"].value() == 3.5
    assert boxes["wavelength_nm"].value() == 22000.0
    assert boxes["scattering_length_um"].value() == 0.004
    assert boxes["scattering_length_um"].text() != "none"
    assert editor.radius_box.value() == 0.05
    assert editor.emitter_boxes["depth_um"].value() == 12.35  # two decimals, no more
    assert window.model.state.emitter.depth_um == 12.3456
    assert window.model.state.tissue_phantom.refractive_index == 3.5  # showing changed nothing

    # Back to usual values, the boxes are as before.
    window.model.set_tissue_phantom("ZINTER_2011_LS100")
    window.request_update()
    settle(window, application)
    assert boxes["refractive_index"].maximum() == 3.0 and boxes["refractive_index"].decimals() == 4
    window.close()


def test_switching_named_designs_shows_each_designs_phantom(application, monkeypatch):
    window, editor = phantom_window(application)
    bar = window.design_bar
    monkeypatch.setattr(bar, "ask_name_and_note", lambda *_: ("Clear", ""))
    bar.add_button.click()
    choose_light(window, PHANTOM_LIGHT)
    editor.emitter_boxes["depth_um"].setValue(300.0)
    settle(window, application)
    monkeypatch.setattr(bar, "ask_name_and_note", lambda *_: ("Phantom", ""))
    bar.add_button.click()

    bar.choose("Clear")
    settle(window, application)
    assert window.model.state.tissue_phantom is None
    assert window.field_editor.light_kind_box.currentData() is True
    bar.choose("Phantom")
    settle(window, application)
    assert window.field_editor.light_kind_box.currentData() == PHANTOM_LIGHT
    assert editor.emitter_boxes["depth_um"].value() == 300.0
    window.close()


def test_a_project_file_opened_shows_its_phantom(application, tmp_path):
    window, editor = phantom_window(application)
    window.model.set_tissue_phantom("ZINTER_2011_LS75")
    window.model.set_emitter(depth_um=77.0)
    path = window.model.save_project(tmp_path / "phantom.raycrafter")
    window.model.clear_tissue_phantom()
    window.request_update()
    settle(window, application)
    assert window.field_editor.light_kind_box.currentData() is not PHANTOM_LIGHT

    window.files.open_recent(path)
    settle(window, application)
    assert window.field_editor.light_kind_box.currentData() == PHANTOM_LIGHT
    assert editor.preset_box.currentData() == "ZINTER_2011_LS75"
    assert editor.emitter_boxes["depth_um"].value() == 77.0
    assert not window.model.has_unsaved_changes()
    window.close()


def test_switching_away_and_back_keeps_the_phantom_and_emitter(application):
    """Rob, 261209: what he typed into the phantom was lost on switching away and back."""
    window, editor = phantom_window(application)
    choose_light(window, PHANTOM_LIGHT)
    settle(window, application)
    editor.phantom_boxes["scattering_length_um"].setValue(42.0)
    editor.emitter_boxes["depth_um"].setValue(250.0)
    settle(window, application)
    choose_light(window, True)
    settle(window, application)
    assert window.model.state.tissue_phantom is None
    choose_light(window, PHANTOM_LIGHT)
    settle(window, application)
    state = window.model.state
    assert state.tissue_phantom.scattering_length_um == 42.0
    assert state.emitter is not None and state.emitter.depth_um == 250.0
    window.close()


# ---------------------------------------------------------------- the phantom's light (live)


def wait_for_phantom_light(window, application, timeout_s=60.0):
    """Let the background run finish and its result reach the window."""
    end = time.monotonic() + timeout_s
    while window.phantom_results.is_computing and time.monotonic() < end:
        application.processEvents()
        time.sleep(0.01)
    application.processEvents()
    assert not window.phantom_results.is_computing


def test_the_phantoms_light_follows_the_scattering_length(application):
    """The readout and the phantom page show the Monte Carlo's shares, and a new scattering
    length changes them. Measured: OBA 1.50% at l_s 100, 0.63% at l_s 1000 (300 um deep)."""
    window, editor = phantom_window(application)
    choose_light(window, PHANTOM_LIGHT)
    editor.phantom_boxes["scattering_length_um"].setValue(100.0)
    editor.emitter_boxes["depth_um"].setValue(300.0)
    settle(window, application)
    wait_for_phantom_light(window, application)
    readout = window.collection_readout
    assert readout.isVisible() and readout.text().startswith("Image plane: ")
    assert "% of collected light" in readout.text()
    assert readout.text().endswith("excluding transmission losses")
    table = editor.results
    ballistic_scattering = float(table.values[0].text().split("%")[0].split()[0])
    assert table.values[1].text().endswith("%")
    assert table.status.text() == ""
    # The shares at every place are in the breakdown window, not in a long tooltip (#429)
    assert len(readout.toolTip()) < 30
    readout.click()
    # First what the optics are judged by, then, below a line, the shares of all that is emitted
    assert readout.dialog.heading.text() == "Of the light the objective collects:"
    shares = readout.dialog.shares
    assert "excluding those losses" in shares.item(1, 0).text()
    assert shares.item(1, 1).font().bold() and not shares.item(0, 1).font().bold()
    below = shares.section_rule.row
    assert "photons emitted" in shares.item(below, 0).text()
    assert shares.item(below + 1, 0).text() == "Leave the tissue top"
    assert not readout.dialog.places.isVisible()
    readout.dialog.hide()

    editor.phantom_boxes["scattering_length_um"].setValue(1000.0)
    settle(window, application)
    wait_for_phantom_light(window, application)
    # Less scattering, a larger share of the collected light is ballistic
    assert float(table.values[0].text().split("%")[0].split()[0]) > ballistic_scattering
    window.close()


def test_the_phantoms_light_says_computing_and_drops_stale_results(application):
    window, editor = phantom_window(application)
    release = threading.Event()
    computed = phantom_results.run_passes

    def held(state, photons):
        release.wait(30.0)
        return computed(state, photons)

    window.phantom_results.compute = held
    choose_light(window, PHANTOM_LIGHT)
    settle(window, application)
    assert window.collection_readout.text() == "Phantom light computing…"
    assert editor.results.status.text() == "computing…"
    stale = window.phantom_results.generation
    editor.phantom_boxes["scattering_length_um"].setValue(500.0)
    settle(window, application)
    assert window.phantom_results.generation == stale + 1
    # A result for the design before the change is dropped.
    window.phantom_results._on_finished(stale, "a result for the old design", True)
    assert window.collection_readout.text() == "Phantom light computing…"
    release.set()
    wait_for_phantom_light(window, application)
    assert window.collection_readout.text().startswith("Image plane: ")
    window.close()


def test_no_phantom_no_phantom_light(application):
    window, editor = phantom_window(application)
    settle(window, application)
    assert window.collection_readout.text().startswith("Light delivered")
    assert window.phantom_results.requested is None
    assert not editor.results.isVisible()
    window.close()


# ---------------------------------------------------------------- the phantom's photons drawn


def finish_phantom_jobs(window, application, timeout_s=60.0):
    """Let the footprint diagram's and the Detector tab's phantom traces finish and be drawn."""
    jobs = [window.footprint_diagram_panel.phantom_job, window.detector_panel.phantom_job]
    start = time.monotonic()
    while any(job.busy for job in jobs) and time.monotonic() - start < timeout_s:
        application.processEvents()
        time.sleep(0.01)
    application.processEvents()
    assert not any(job.busy for job in jobs)


def phantom_tabs_window(application):
    """The relay in water with the Footprint diagram and Detector tabs in front."""
    window, _editor = phantom_window(application)
    window.show_tab(window.footprint_diagram_panel)
    window.show_tab(window.detector_panel)
    return window


def test_the_footprint_and_detector_show_the_phantoms_photons_and_follow_its_scattering(
    application,
):
    window = phantom_tabs_window(application)
    footprint, detector = window.footprint_diagram_panel, window.detector_panel
    choose_light(window, PHANTOM_LIGHT)
    window.model.set_emitter(depth_um=300.0)
    settle(window, application)
    window.show_tab(detector)  # its tab appears with the phantom
    settle(window, application)
    finish_phantom_jobs(window, application)
    assert "Tissue phantom photons" in footprint.plot_widget.toolTip()
    assert "inside the \u00d820 mm aperture" in footprint.plot_widget.toolTip()
    assert not footprint.fill_beams_box.isEnabled()  # the fields' rays are not drawn
    assert detector.density.item.isVisible()
    assert "emitted photons reach the image plane" in detector.getPlotItem().titleLabel.text
    before = (footprint.density.shown, detector.density.shown, footprint.plot_widget.toolTip())
    assert before[0].shares.sum() > 0 and before[1].shares.sum() > 0

    window.model.set_tissue_phantom(scattering_length_um=1000.0)  # far less scattering
    settle(window, application)
    finish_phantom_jobs(window, application)
    after = (footprint.density.shown, detector.density.shown, footprint.plot_widget.toolTip())
    assert after[2] != before[2]  # the shares
    assert after[0].shares.sum() < before[0].shares.sum()  # less light escapes the tissue
    assert not np.array_equal(after[1].shares, before[1].shares)

    choose_light(window, True)  # object points: the rays again, as before
    settle(window, application)
    assert "Tissue phantom" not in footprint.plot_widget.toolTip()
    assert footprint.fill_beams_box.isEnabled()
    assert window.tabs_holding(detector) is None  # no phantom, no detector: no tab
    window.close()


def test_without_a_phantom_nothing_is_traced_on_a_thread(application):
    window = phantom_tabs_window(application)
    settle(window, application)
    assert not window.footprint_diagram_panel.phantom_job.busy
    assert not window.detector_panel.phantom_job.busy
    assert window.footprint_diagram_panel.density.shown is None
    assert "max radius" in window.footprint_diagram_panel.plot_widget.toolTip()
    window.close()


def test_a_phantom_job_hands_back_only_the_latest_result(application):
    job = PhantomJob()
    shown = []
    job.finished.connect(shown.append)
    release = threading.Event()
    job.request("first", lambda: release.wait(10) and "first")
    job.request("second", lambda: "second")  # waits for the first, which is then dropped
    job.request("third", lambda: "third")  # replaces the second before it starts
    release.set()
    start = time.monotonic()
    while job.busy and time.monotonic() - start < 10:
        application.processEvents()
        time.sleep(0.01)
    application.processEvents()
    assert shown == ["third"]
    assert not job.request("third", lambda: "again")  # already shown: nothing runs


def test_going_back_to_the_shown_design_mid_run_hands_it_back_again(application):
    """Undo to what is shown while another run is under way: that run's result is dropped, so
    the shown one is handed back again and the panel's "computing" caption does not stick."""
    job = PhantomJob()
    shown = []
    job.finished.connect(shown.append)
    job.request("A", lambda: "A")
    start = time.monotonic()
    while job.busy and time.monotonic() - start < 10:
        application.processEvents()
        time.sleep(0.01)
    application.processEvents()
    release = threading.Event()
    assert job.request("B", lambda: release.wait(10) and "B")
    assert not job.request("A", lambda: "A again")  # shown already: nothing runs
    release.set()
    start = time.monotonic()
    while job.busy and time.monotonic() - start < 10:
        application.processEvents()
        time.sleep(0.01)
    application.processEvents()
    assert shown == ["A", "A"]


def test_an_afocal_phantom_design_greys_the_image_tabs_as_the_report_leaves_them_out(
    application,
):
    """#348: with a phantom, a collimated output and a detector the report left out the image
    cards (#335) while the window still showed the spot, ray fan and other tabs, judging the
    ballistic rays of a design with no image. Both now follow ``availability``."""
    from raycrafter.core.availability import AFOCAL_PHANTOM_REASON, NOT_FOR_AFOCAL_PHANTOM
    from raycrafter.gui.analysis_modes import Mode
    from raycrafter.report import phantom_report
    from tests.test_unit.test_phantom_report import afocal_phantom_model

    window = MainWindow()
    window.show()
    window.model.state = afocal_phantom_model().state
    window.show_replaced_design()
    window.update_slow_plots()

    def tab_state(panel):
        tabs = window.tabs_holding(panel)
        index = tabs.indexOf(panel)
        return tabs.isTabEnabled(index), tabs.tabToolTip(index)

    image_tabs = {
        "spot_diagram": window.spot_panel,
        "ray_fan": window.ray_fan_panel,
        "through_focus": window.through_focus_panel,
        "focal_rays": window.focal_rays_panel,
        "mtf": window.mtf_panel,
        "psf": window.psf_panel,
        "two_photon": window.two_photon_panel,
        "opd_fan": window.opd_fan_panel,
        "wavefront_map": window.wavefront_map_panel,
        "footprint": window.footprint_panel,
        "footprint_diagram": window.footprint_diagram_panel,
        "rms_vs_field": window.quality_panel,
    }
    for kind, panel in image_tabs.items():
        assert kind in NOT_FOR_AFOCAL_PHANTOM
        assert tab_state(panel) == (False, AFOCAL_PHANTOM_REASON), kind
        # The report leaves out the card of each (the spot diagram's card is "spot").
        card = "spot" if kind == "spot_diagram" else kind
        assert card in phantom_report.AFOCAL_LEFT_OUT
    # The phantom's light, the distortion and the other field plots stay.
    for panel in (
        window.detector_panel,
        window.distortion_panel,
        window.vignetting_panel,
        window.back_aperture_panel,
    ):
        assert tab_state(panel)[0]
    # The emitter is deeper than the focus: its unscattered rays come to a far, chance focus.
    assert tab_state(window.curvature_panel) == (False, AFOCAL_PHANTOM_REASON)
    # Every tab of Wavefront is greyed, so its button is, with the reason.
    button = window.mode_buttons.buttons[Mode.WAVEFRONT]
    assert not button.isEnabled() and button.toolTip() == AFOCAL_PHANTOM_REASON
    assert window.mode_buttons.buttons[Mode.RAYS].isEnabled()  # the Detector tab

    # Without the detector it is an ordinary design again.
    window.model.remove_detector()
    window.update_slow_plots()
    assert tab_state(window.spot_panel) == (True, "")
    window.close()
