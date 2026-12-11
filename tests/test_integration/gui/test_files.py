"""GUI tests: the File menu: new, save, open, import, export and unsaved changes."""

import time

import numpy as np
import pytest
from matplotlib.image import imsave
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox

from raycrafter.core import image_simulation
from raycrafter.core.examples import EXAMPLES
from raycrafter.core.model import OpticalModel
from raycrafter.gui import file_actions, recent_files
from raycrafter.gui.main_window import EDIT_MENU_TITLE, MainWindow
from raycrafter.gui.step_export_dialog import StepExportDialog
from raycrafter.report import build_report_html
from tests.act508 import act508_model


def test_file_menu_new_save_open_import_and_export(
    application, discard_unsaved_changes, monkeypatch, tmp_path
):
    window = MainWindow(act508_model())
    menu_titles = [action.text() for action in window.menuBar().actions()]
    assert menu_titles == [
        "RayCrafter",
        "File",
        EDIT_MENU_TITLE,
        "View",
        "Analyse",
        "Teaching",
        "Help",
    ]
    file_menu = window.menuBar().actions()[1].menu()
    assert [action.text() for action in file_menu.actions() if action.text()] == [
        "New", "New from Example", "Open...", "Open Recent", "Save", "Save As...",
        "Save Without Original ZMX...", "Import ZMX...", "Re-import Original ZMX...",
        "Export ZMX...", "Export STEP...",
    ]  # fmt: skip
    assert not window.model.has_unsaved_changes()  # the start-up bench counts as saved
    assert window.windowTitle() == "Untitled[*] - RayCrafter"
    assert window.context_bar.document_title.text().startswith("Untitled")

    # Save with no project file yet asks where, adds the extension and marks the design saved.
    window.model.add_lens("AC254-050-A")
    window.model.flip_lens(1)
    window.model.add_field()
    window.record_undo_step()  # what a redraw does once a change is complete
    assert window.isWindowModified()
    project_path = tmp_path / "design.raycrafter"
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *_args: (str(tmp_path / "design"), "")
    )
    assert window.files.save()
    assert window.model.project_path == project_path
    assert window.windowTitle() == "design.raycrafter[*] - RayCrafter"
    assert not window.isWindowModified()

    # Export ZMX writes the file but leaves the design unsaved.
    window.model.state.image_z += 5.0
    zmx_path = tmp_path / "design.zmx"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args: (str(zmx_path), ""))
    assert window.files.export_zmx() and zmx_path.exists()
    assert window.model.has_unsaved_changes()

    # New after a change asks first (the fixture answers "Discard"), then empties the bench.
    window.files.new_design()
    assert len(discard_unsaved_changes) == 1
    assert window.model.state.elements == [] and len(window.side_view.element_graphics) == 0
    assert window.windowTitle() == "Untitled[*] - RayCrafter"

    # Open brings the project back, with both fields, part numbers and orientation.
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_args: (str(project_path), ""))
    window.files.open_project()
    lenses = window.model.state.elements
    assert [lens.part_number for lens in lenses] == ["ACT508-200-A", "AC254-050-A"]
    assert lenses[1].flipped and len(window.side_view.element_graphics) == 2
    assert len(window.model.state.fields) == 2
    assert not window.model.has_unsaved_changes()

    # Import ZMX brings in the exported system, which has no project file yet.
    save_without_import = window.files.save_without_import_action
    reimport = window.files.reimport_zmx_action
    assert not save_without_import.isEnabled() and not reimport.isEnabled()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_args: (str(zmx_path), ""))
    window.files.import_zmx()
    assert window.model.project_path is None
    assert window.model.state.imported_from.file_name == "design.zmx"
    assert window.windowTitle() == "Untitled (imported from design.zmx)[*] - RayCrafter"
    assert not window.model.has_unsaved_changes()
    assert save_without_import.isEnabled() and reimport.isEnabled()

    # Once the design is edited, the title says so.
    window.model.state.image_z += 5.0
    window.record_undo_step()
    assert window.windowTitle() == "Untitled (imported from design.zmx, modified)[*] - RayCrafter"

    # Re-import Original ZMX asks first, as the edits would be lost; No leaves them.
    answers = []
    edited_image_z = window.model.state.image_z

    def answer_with(button):
        def question(*_args):
            answers.append(button)
            return button

        return question

    monkeypatch.setattr(QMessageBox, "question", answer_with(QMessageBox.StandardButton.No))
    window.files.reimport_zmx()
    assert len(answers) == 1 and window.model.state.image_z == edited_image_z
    monkeypatch.setattr(QMessageBox, "question", answer_with(QMessageBox.StandardButton.Yes))
    window.files.reimport_zmx()
    assert len(answers) == 2 and window.model.state.image_z == edited_image_z - 5.0
    assert not window.model.state.modified_since_import() and reimport.isEnabled()
    assert window.windowTitle() == "Untitled (imported from design.zmx)[*] - RayCrafter"
    window.files.reimport_zmx()  # nothing was changed: no question
    assert len(answers) == 2
    window.undo()  # the re-import is an undo step: the edited bench comes back
    assert window.model.state.image_z == edited_image_z

    window.model.state.image_z += 5.0
    window.record_undo_step()

    # Save Without Original ZMX asks first, then saves a design that is no longer an import.
    monkeypatch.setattr(QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Save)
    assert window.files.save_without_import()
    assert window.model.state.imported_from is None and not save_without_import.isEnabled()
    assert window.windowTitle() == "design.zmx.raycrafter[*] - RayCrafter"
    window.close()


def test_unsaved_changes_can_cancel_new(application, monkeypatch):
    window = MainWindow(act508_model())
    window.model.add_lens("AC254-050-A")
    monkeypatch.setattr(QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Cancel)
    window.files.new_design()
    assert len(window.model.state.elements) == 2  # nothing was thrown away
    window.model.mark_saved()  # so the window can close without asking
    window.close()


def test_opening_a_project_with_lock_focus_on_leaves_nothing_unsaved(
    application, monkeypatch, tmp_path
):
    """Lock focus refocusing an opened design once made it look changed (found in review)."""
    window = MainWindow(act508_model())
    window.show()
    window.model.state.image_z += 20.0  # saved away from best focus
    project_path = tmp_path / "design.raycrafter"
    window.model.save_project(project_path)
    window.lock_focus_button.setChecked(True)
    application.processEvents()

    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", lambda *_args, **_kw: (str(project_path), "")
    )
    window.files.open_project()
    application.processEvents()
    window.recompute_and_redraw()
    assert not window.model.has_unsaved_changes()
    window.close()


def test_new_from_example_opens_the_microscope_with_its_readouts(application):
    window = MainWindow(act508_model())
    window.show()
    file_menu = window.menuBar().actions()[1].menu()
    examples_menu = next(
        action.menu() for action in file_menu.actions() if action.text() == "New from Example"
    )
    next(a for a in examples_menu.actions() if a.text() == "Basic microscope").trigger()
    window.recompute_and_redraw()
    window.update_slow_plots()

    assert window.model.state.has_finite_object
    assert not window.model.has_unsaved_changes()
    text = window.status_label.text()
    assert "M=-20.00x" in text and "image y=0.000 mm" in text and "f/" not in text
    window.model.select_field(1)
    window.update_mtf_tab()
    assert "y = +0.50 mm" in window.mtf_panel.getPlotItem().titleLabel.text
    assert "Magnification" in build_report_html(window.model)


def test_help_has_the_tutorials_and_the_examples(application, discard_unsaved_changes):
    window = MainWindow(act508_model())
    window.show()
    help_menu = next(a.menu() for a in window.menuBar().actions() if a.text() == "Help")
    names = [action.text() for action in help_menu.actions()]
    assert "Examples" in names
    teaching_menu = next(a.menu() for a in window.menuBar().actions() if a.text() == "Teaching")
    assert "Optics tutorials" in [action.text() for action in teaching_menu.actions()]
    examples_menu = next(a.menu() for a in help_menu.actions() if a.text() == "Examples")
    assert [action.text() for action in examples_menu.actions()] == list(EXAMPLES)
    for action in examples_menu.actions():
        action.trigger()
        window.recompute_and_redraw()
        window.update_slow_plots()
        assert window.model.state.elements == EXAMPLES[action.text()]().elements
        assert not window.model.has_unsaved_changes()
    window.close()


def test_open_recent_lists_files_opens_them_and_drops_missing_ones(
    application, discard_unsaved_changes, monkeypatch, tmp_path
):
    window = MainWindow(act508_model())
    file_menu = window.menuBar().actions()[1].menu()
    recent_menu = window.files.recent_menu

    def listed():
        file_menu.aboutToShow.emit()  # what pressing File does
        return [action.text() for action in recent_menu.actions()]

    assert listed() == [] and not recent_menu.isEnabled()

    # Saving, importing and opening each put the file at the top.
    first, second = tmp_path / "first.raycrafter", tmp_path / "R&D.raycrafter"
    for path in (first, second):
        monkeypatch.setattr(
            QFileDialog, "getSaveFileName", lambda *_args, path=path: (str(path), "")
        )
        assert window.files.save_as()
    zmx_path = tmp_path / "system.zmx"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args: (str(zmx_path), ""))
    assert window.files.export_zmx()
    assert listed() == ["R&&D.raycrafter", "first.raycrafter"]  # an export is not listed
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_args: (str(zmx_path), ""))
    window.files.import_zmx()
    assert listed() == ["system.zmx", "R&&D.raycrafter", "first.raycrafter"]
    assert recent_menu.isEnabled()

    # Choosing a project opens it, asking first about unsaved changes.
    window.model.add_field()
    recent_menu.actions()[2].trigger()
    assert len(discard_unsaved_changes) == 1
    assert window.model.project_path == first and len(window.model.state.fields) == 1
    assert listed() == ["first.raycrafter", "system.zmx", "R&&D.raycrafter"]

    # Choosing a Zemax file imports it again.
    recent_menu.actions()[1].trigger()
    assert window.model.state.imported_from.file_name == "system.zmx"

    # A file deleted since is gone from the list the next time File is pressed.
    second.unlink()
    assert listed() == ["system.zmx", "first.raycrafter"]
    assert recent_files.read_recent_files() == [zmx_path, first]


def test_export_step_writes_a_file_or_offers_to_install_the_library(
    application, monkeypatch, tmp_path
):
    window = MainWindow(act508_model())
    messages = []
    monkeypatch.setattr(
        QMessageBox, "information", lambda _parent, title, text: messages.append(text)
    )
    monkeypatch.setattr(StepExportDialog, "ask", lambda _parent, _rings: 2)
    # An unexpected error box would otherwise wait for ever with no screen to close it on.
    monkeypatch.setattr(QMessageBox, "critical", lambda _parent, _title, text: pytest.fail(text))
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *_args: (str(tmp_path / "design"), "")
    )

    assert window.files.export_step()
    assert "Field 0 rays" in (tmp_path / "design.step").read_text() and messages == []
    assert window.files.step_ray_rings == 2  # offered again next time
    assert QApplication.overrideCursor() is None  # the wait cursor is gone

    window.model.insert_element(window.model.make_paraxial_lens(50.0, z=300.0))
    assert window.files.export_step()
    assert "Paraxial" in messages.pop()

    # Without the library, nothing is asked and nothing written; the install is offered.
    offers = []
    monkeypatch.setattr(file_actions, "step_available", lambda: False)
    monkeypatch.setattr(file_actions, "offer_cad_install", offers.append)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args: pytest.fail("asked"))
    assert not window.files.export_step()
    assert offers == [window]


def test_step_dialog_offers_rays_with_the_last_choice_selected(application):
    dialog = StepExportDialog(None, ray_rings=2)
    assert dialog.rays.currentData() == 2
    assert dialog.rays.itemText(dialog.rays.findData(0)) == "None"
    assert dialog.rays.itemText(dialog.rays.findData(1)) == "7 for each field"


def test_the_status_bar_gives_the_glass_numbers_and_opens_them(
    application, discard_unsaved_changes
):
    window = MainWindow(act508_model())
    window.show()
    window.update_slow_plots()
    readout = window.glass_readout
    assert readout.isVisible() and "Glass/coatings 9" in readout.text() and "fs²" in readout.text()

    readout.click()
    dialog = readout.dialog
    assert dialog.table.rowCount() == 2  # the one lens, and all of them
    short = dialog.output_label.text()
    dialog.pulse_box.setValue(1000.0)
    assert dialog.output_label.text() != short and dialog.output_label.text().startswith("1,00")

    window.files.new_from_example("Basic microscope")  # ideal lenses: no glass
    window.update_slow_plots()
    assert not readout.isVisible() and dialog.table.rowCount() == 0
    assert "No lens of real glass" in dialog.heading.text()
    window.close()


def test_the_vignetting_tab_draws_when_shown(application, discard_unsaved_changes):
    window = MainWindow(act508_model())
    window.show()
    window.mtf_tabs.setCurrentWidget(window.vignetting_panel)
    window.update_slow_plots()

    panel = window.vignetting_panel
    names = [item.name() for item in panel.getPlotItem().listDataItems()]
    assert names[:2] == ["transmitted", "relative illumination"]
    assert "At 10 deg" in panel.toolTip() and "first lens stands in" in panel.toolTip()
    window.close()


def test_the_psf_and_strehl_tabs_draw_when_shown(application, discard_unsaved_changes):
    window = MainWindow(act508_model())
    window.show()
    window.spot_tabs.setCurrentWidget(window.psf_panel)
    window.field_tabs.setCurrentWidget(window.wavefront_panel)
    window.update_slow_plots()

    psf = window.psf_panel
    assert "Strehl 1.000" in psf.plot_widget.getPlotItem().titleLabel.text
    assert psf.image.image.shape == (128, 128)
    psf.second_button.setChecked(True)  # logarithmic
    assert psf.image.image.min() >= -4.0 and psf.image.image.max() == 0.0

    wavefront = window.wavefront_panel
    assert len(wavefront.plot_widget.getPlotItem().listDataItems()) == 1  # one wavelength
    wavefront.second_button.setChecked(True)
    axis = wavefront.plot_widget.getPlotItem().getAxis("left")
    assert axis.labelText == "RMS wavefront (waves)"

    window.files.new_from_example("4f scan system")  # collimated: no image
    window.update_slow_plots()
    # No PSF, but still a Strehl ratio, against a plane wave (#114).
    index = window.spot_tabs.indexOf(psf)
    assert not window.spot_tabs.isTabEnabled(index) and window.spot_tabs.currentWidget() is not psf
    assert "collimated" in window.spot_tabs.tabToolTip(index)
    assert "against a plane wave" in wavefront.plot_widget.getPlotItem().titleLabel.text
    window.close()


def test_the_colour_tab_draws_the_chosen_view_when_shown(application, discard_unsaved_changes):
    window = MainWindow(act508_model())
    window.show()
    window.model.add_field()  # a copy of the 555 nm field, which is then selected
    window.model.state.selected_field.wavelength_nm = 486.1
    panel = window.colour_panel
    window.update_slow_plots()
    assert not panel.spot_plot.getPlotItem().listDataItems()  # nothing while another tab shows

    window.field_tabs.setCurrentWidget(panel)
    window.update_slow_plots()
    spot = panel.spot_plot.getPlotItem()
    assert "Combined RMS radius" in spot.titleLabel.text
    assert [label.text for _sample, label in panel.spot_legend.items] == ["486.1 nm", "555 nm"]

    panel.choose_view("colour_mtf")  # computed as soon as it is chosen
    assert len(panel.mtf_plot.getPlotItem().listDataItems()) == 4  # two curves, two limits

    panel.choose_view("focal_shift")
    assert "mm apart" in panel.shift_plot.getPlotItem().titleLabel.text
    window.close()


def test_the_image_simulation_window_renders_when_asked(
    application, discard_unsaved_changes, tmp_path
):
    window = MainWindow(act508_model())
    window.show()
    window.image_simulation_action.trigger()
    simulation_window = window.image_window
    assert simulation_window.isVisible() and simulation_window.result is None

    simulation_window.pixels_box.setCurrentIndex(simulation_window.pixels_box.findData(200))
    simulation_window.render_image()
    assert simulation_window.render_button.text() == "Stop"
    assert not simulation_window.render_button.isEnabled()  # not for a double click's second
    simulation_window.wait_until_rendered()
    assert simulation_window.render_button.isEnabled()
    assert simulation_window.render_button.text() == "Render"
    assert simulation_window.image_item.image.shape == (200, 200, 3)
    assert "656.3" in simulation_window.image_plot.getPlotItem().titleLabel.text

    window.update_slow_plots()
    assert simulation_window.stale_label.isHidden()  # nothing has changed
    window.model.state.image_z += 5.0
    window.update_slow_plots()
    assert not simulation_window.stale_label.isHidden()

    path = tmp_path / "stripes.png"
    imsave(path, np.tile([[0.0, 1.0]], (10, 10)), cmap="gray")
    simulation_window.add_picture(str(path))
    simulation_window.render_image()
    simulation_window.stop()
    assert not simulation_window.is_rendering
    simulation_window.render_image()
    application.processEvents()  # the stopped one's late "finished" leaves this one running
    window.files.new_from_example("4f scan system")  # while rendering the old design
    simulation_window.wait_until_rendered()
    assert simulation_window.source_item.image.shape == (10, 20, 3)
    simulation_window.render_image()
    simulation_window.wait_until_rendered()
    assert "collimated" in simulation_window.notes_label.text()

    simulation_window.render_image()
    window.close()  # stops it
    assert not simulation_window.is_rendering


def test_a_stopped_rendering_leaves_the_old_image_marked_as_old(
    application, discard_unsaved_changes, monkeypatch
):
    window = MainWindow(act508_model())
    window.show()
    window.image_simulation_action.trigger()
    simulation_window = window.image_window
    simulation_window.pixels_box.setCurrentIndex(simulation_window.pixels_box.findData(200))
    simulation_window.render_image()
    simulation_window.wait_until_rendered()
    window.model.state.image_z += 5.0
    window.update_slow_plots()

    monkeypatch.setattr(image_simulation, "render_image", lambda _plan, _progress: None)
    simulation_window.render_image()
    simulation_window.wait_until_rendered()

    assert not simulation_window.stale_label.isHidden()
    window.close()


def test_the_render_button_stops_a_rendering_under_way(
    application, discard_unsaved_changes, monkeypatch
):
    def until_asked_to_stop(_plan, progress):
        while progress(0.5):
            time.sleep(0.005)

    window = MainWindow(act508_model())
    window.show()
    window.image_simulation_action.trigger()
    simulation_window = window.image_window
    monkeypatch.setattr(image_simulation, "render_image", until_asked_to_stop)

    try:
        simulation_window.render_button.click()
        assert simulation_window.is_rendering
        # "Stop" works once a double click's time has passed; a slow machine may take longer.
        deadline = time.monotonic() + 10.0
        while not simulation_window.render_button.isEnabled() and time.monotonic() < deadline:
            QTest.qWait(50)
        assert simulation_window.render_button.isEnabled(), simulation_window.stop_delay.isActive()
        simulation_window.render_button.click()

        assert not simulation_window.is_rendering
        assert simulation_window.render_button.text() == "Render"
    finally:
        simulation_window.stop()  # a thread left running would abort the whole test run
        window.close()


def test_a_window_with_no_model_opens_the_default_design_untitled_unmodified_and_as_saved(
    application,
):
    """What gui.app.main builds: the packaged default design, not marked as changed."""
    saved_image_z = OpticalModel().state.image_z
    window = MainWindow()
    assert window.windowTitle() == "Untitled[*] - RayCrafter"
    assert not window.isWindowModified()
    assert window.model.project_path is None
    assert len(window.model.state.fields) == 3
    # It opens as Rob saved it: an autofocus would move its image plane by about 0.1 mm.
    assert window.model.state.image_z == saved_image_z
    window.close()


def test_a_window_given_a_model_autofocuses_it_unless_told_not_to(application):
    unfocused = act508_model()
    image_z_before = unfocused.state.image_z
    window = MainWindow(unfocused)
    assert window.model.state.image_z != image_z_before
    window.close()
    kept = act508_model()
    kept_image_z = kept.state.image_z
    window = MainWindow(kept, focus_on_start=False)
    assert window.model.state.image_z == kept_image_z
    window.close()


def test_exporting_the_default_design_says_what_was_left_out_without_blocking(
    application, modal_messages, monkeypatch, tmp_path
):
    """Its three beams of different wavelengths do not go into a ZMX file, so the export says
    so in a modal box: the fixture records it, as an unpatched box hung the headless run."""
    window = MainWindow()
    zmx_path = tmp_path / "default.zmx"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args: (str(zmx_path), ""))
    assert window.files.export_zmx() and zmx_path.exists()
    assert [title for title, _text in modal_messages] == ["Exported with parts left out"]
    window.close()
