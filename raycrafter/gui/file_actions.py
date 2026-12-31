"""The File menu of the main window: New, Open, Open Recent, Save, Save As,
Import ZMX, and Export > ZMX, STEP and SVG.

A design is saved as a RayCrafter project (``raycrafter.core.project_file``), which keeps
everything. A Zemax file is a lossy exchange format: Import ZMX replaces the design with the
file's system (asking which configuration, if it has several: ``zmx_configuration_dialog``),
and Export ZMX writes the system out but does not count as saving the design, so quitting
after an export still asks to save. The window title shows the project file's
name, and marks it as modified when there are unsaved changes. For an imported design it
also names the Zemax file and says whether the design has changed since the import.

An imported design keeps the original ZMX file and the bench as imported, in its project
file too. "Save Without Original ZMX" saves the project without them, so from then on the
design is no longer an import.

Export SVG writes the bench and the plots as SVG files (``raycrafter.gui.svg_export_dialog``).

Export STEP writes the lenses' shapes, and if wanted the rays, for CAD tools. It needs the optional CAD library, and
offers to install it (and restart) if it is missing.

The example submenus of Help (built here, by ``add_examples_menus``) start from one of
``raycrafter.core.examples.EXAMPLES``, such as a basic microscope. New, an example, Open, Open
Recent, Import ZMX and Quit ask first if the design has unsaved changes.

Open Recent lists the last files opened, saved or imported from this menu
(``raycrafter.gui.recent_files``). Each time the File menu opens, those that no longer exist
are removed from the list.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import QApplication, QFileDialog, QMenu, QMessageBox

from raycrafter.core.examples import EXAMPLE_MENUS, EXAMPLE_VIEWS
from raycrafter.core.project_file import FILE_EXTENSION, ProjectFileError
from raycrafter.core.step_export import (
    STEP_SUFFIXES,
    StepExportError,
    step_available,
)
from raycrafter.core.zmx_configurations import read_configurations
from raycrafter.core.zmx_errors import read_zmx_text
from raycrafter.core.zmx_import import ZmxImportError
from raycrafter.core.zmx_left_out import left_out_message
from raycrafter.gui import recent_files
from raycrafter.gui.cad_install import offer_cad_install
from raycrafter.gui.step_export_dialog import StepExportDialog
from raycrafter.gui.svg_export_dialog import SvgExportDialog
from raycrafter.gui.tool_icons import unsaved_design_icon
from raycrafter.gui.tool_palette import Tool
from raycrafter.gui.zmx_configuration_dialog import ask_configuration
from raycrafter.report.report_process import ReportProcess

if TYPE_CHECKING:
    from raycrafter.gui.main_window import MainWindow

PROJECT_FILTER = f"RayCrafter projects (*{FILE_EXTENSION})"
ZMX_FILTER = "Zemax files (*.zmx)"
INSERT_FILTER = "Zemax and Optiland files (*.zmx *.json)"
STEP_FILTER = "STEP files (*.step *.stp)"
UNTITLED_NAME = "Untitled"
STATUS_MESSAGE_MS = 5000


def _ask_to_save(window: MainWindow, text: str) -> QMessageBox.StandardButton:
    """Ask about the edited design with the same choices as Qt's standard question."""
    dialog = QMessageBox(window)
    dialog.setWindowTitle("Unsaved changes")
    dialog.setText(text)
    dialog.setIconPixmap(unsaved_design_icon().pixmap(QSize(56, 56), window.devicePixelRatioF()))
    buttons = QMessageBox.StandardButton
    dialog.setStandardButtons(buttons.Save | buttons.Discard | buttons.Cancel)
    dialog.setDefaultButton(buttons.Save)
    dialog.setEscapeButton(buttons.Cancel)
    return buttons(dialog.exec())


class FileActions:
    """Carries out the File menu on the window's model, asking the user where needed.

    Parameters
    ----------
    window : MainWindow
        The window whose design is saved and replaced, and which is redrawn afterwards.
    """

    def __init__(self, window: MainWindow) -> None:
        self.window = window
        self.save_without_import_action: QAction | None = None  # set by build_menu
        self.reimport_zmx_action: QAction | None = None  # set by build_menu
        self.recent_menu: QMenu | None = None  # set by build_menu
        self.step_ray_rings = 0  # the last choice of rays for a STEP file
        self.svg_process: ReportProcess | None = None  # writes SVG files; started when first used

    def build_menu(self, file_menu: QMenu) -> None:
        """Fill the window's File menu with these actions."""

        def add_action(text: str, slot, shortcut=None) -> QAction:
            action = file_menu.addAction(text)
            action.triggered.connect(slot)
            if shortcut is not None:
                action.setShortcut(QKeySequence(shortcut))
            return action

        add_action("New", self.new_design, QKeySequence.StandardKey.New)
        add_action("Open...", self.open_project, QKeySequence.StandardKey.Open)
        self.recent_menu = file_menu.addMenu("Open Recent")
        self.recent_menu.setToolTipsVisible(True)  # each entry's tooltip is its full path
        # Checked every time File is opened, as files can be moved or deleted at any time.
        file_menu.aboutToShow.connect(self.update_recent_menu)
        self.update_recent_menu()
        add_action("Save", self.save, QKeySequence.StandardKey.Save)
        add_action("Save As...", self.save_as, QKeySequence.StandardKey.SaveAs)
        self.save_without_import_action = add_action(
            "Save Without Original ZMX...", self.save_without_import
        )
        file_menu.addSeparator()
        add_action("Import ZMX...", self.import_zmx)
        self.reimport_zmx_action = add_action("Re-import Original ZMX...", self.reimport_zmx)
        add_action("Insert custom optics...", self.insert_from_file)
        export_menu = file_menu.addMenu("Export")
        for text, slot in (
            ("Export ZMX...", self.export_zmx),
            ("Export STEP...", self.export_step),
            ("Export SVG...", self.export_svg),
        ):
            export_menu.addAction(text).triggered.connect(slot)

    def add_examples_menus(self, menu: QMenu) -> None:
        """Add the submenus of example designs (``EXAMPLE_MENUS``) to ``menu`` (Help)."""
        for title, examples in EXAMPLE_MENUS.items():
            examples_menu = menu.addMenu(title)
            for name in examples:
                action = examples_menu.addAction(name)
                # Bind the name now; the lambda would otherwise see the loop's last one.
                action.triggered.connect(lambda _checked, name=name: self.new_from_example(name))

    @property
    def model(self):
        """The window's model (looked up each time, so it is never a stale reference)."""
        return self.window.model

    # ------------------------------------------------------------------ asking first

    def ready_to_replace(self, action_text: str) -> bool:
        """Before another design replaces the one on the bench: end any lesson, so that what
        follows acts on the user's own design, and ask about its unsaved changes."""
        lesson_left = self.window.lessons.leave_lesson(action_text)
        return lesson_left and self.confirm_discard_changes(action_text)

    def confirm_discard_changes(self, action_text: str) -> bool:
        """If there are unsaved changes, ask whether to save them first.

        Parameters
        ----------
        action_text : str
            What is about to happen, e.g. "starting a new design".

        Returns
        -------
        bool
            True to go ahead (nothing to lose, saved, or discarded); False to stop.
        """
        if not self.model.has_unsaved_changes():
            return True
        answer = _ask_to_save(
            self.window,
            f"The design has changed since it was last saved. Save it before {action_text}?",
        )
        if answer == QMessageBox.StandardButton.Save:
            return self.save()
        return answer == QMessageBox.StandardButton.Discard

    # --------------------------------------------------------------- project files

    def new_design(self) -> None:
        """File > New: an empty bench with one default field."""
        if not self.ready_to_replace("starting a new design"):
            return
        self.model.new_design()
        self.show_replaced_design()

    def new_from_example(self, name: str) -> None:
        """An example submenu of Help > ``name``: start again from that example design."""
        if not self.ready_to_replace("starting a new design"):
            return
        self.model.new_design_from_example(name)
        self.show_replaced_design()
        self.window.show_opening_view(EXAMPLE_VIEWS[name])

    def new_design_with(self, build: Callable[[], object]) -> bool:
        """Start a new design and let ``build`` put what it is made of on the empty bench, as
        the Instruments menu does, asking first as File > New does. The result is unsaved, and
        undo starts from it.

        Returns
        -------
        bool
            False if the user chose to stop; nothing is changed then.
        """
        if not self.ready_to_replace("starting a new design"):
            return False
        self.model.new_design()
        build()
        self.model.clear_undo_history()
        self.show_replaced_design(counts_as_saved=False)
        return True

    def open_project(self) -> None:
        """File > Open: replace the design with a saved project."""
        if not self.ready_to_replace("opening another design"):
            return
        file_path, _selected_filter = QFileDialog.getOpenFileName(
            self.window, "Open RayCrafter project", self._start_folder(), PROJECT_FILTER
        )
        if not file_path:
            return  # dialog cancelled
        self._load_project(file_path)

    def open_recent(self, file_path: Path) -> None:
        """File > Open Recent: open a listed project, or import a listed Zemax file again."""
        is_zmx = file_path.suffix.lower() == ".zmx"
        action_text = "importing another design" if is_zmx else "opening another design"
        if not self.ready_to_replace(action_text):
            return
        if is_zmx:
            self._load_zmx(str(file_path))
        else:
            self._load_project(str(file_path))

    def update_recent_menu(self) -> None:
        """Fill Open Recent with the listed files that still exist; grey it out if none do."""
        assert self.recent_menu is not None  # build_menu makes it before calling this
        self.recent_menu.clear()
        paths = recent_files.remove_missing_files()
        names = [path.name for path in paths]
        for path in paths:
            text = path.name
            if names.count(path.name) > 1:  # tell files of the same name apart
                text += f" ({path.parent})"
            # A single "&" would be read as marking a keyboard shortcut.
            action = self.recent_menu.addAction(text.replace("&", "&&"))
            action.setToolTip(str(path))
            action.triggered.connect(lambda _checked, path=path: self.open_recent(path))
        self.recent_menu.setEnabled(bool(paths))

    def _load_project(self, file_path: str) -> None:
        try:
            notes = self.model.load_project(file_path)
        except ProjectFileError as error:
            QMessageBox.critical(
                self.window, "Open failed", f"Could not open {file_path}:\n{error}"
            )
            return
        self.show_replaced_design()
        self.remember(file_path)
        self._show_status(
            " ".join([f"Opened {file_path}.", *notes]) if notes else f"Opened {file_path}"
        )

    def open_downloaded_design(self, data: bytes, name: str) -> str:
        """Open a design that arrived as bytes, as File > Open would (#292).

        Asks first if the bench has unsaved changes, and refuses a file of a newer format in
        the usual way. The design has no project file, so Save asks where to put it (the bytes
        came from a web page, not from a place the user chose).

        Returns
        -------
        str
            A sentence saying the design is open.

        Raises
        ------
        ValueError
            With the reason, if the design was not opened (the user kept the bench, or the
            file could not be read).
        """
        if not self.ready_to_replace("opening another design"):
            raise ValueError(f"{name} was not opened: you kept the design on the bench.")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / Path(name).name
            path.write_bytes(data)
            try:
                self.model.load_project(path)
            except ProjectFileError as error:
                raise ValueError(f"RayCrafter could not open {name}: {error}") from error
        self.model.project_path = None
        self.show_replaced_design()
        self._show_status(f"Opened {name} from the evaluation site")
        return f"Opened {name} in RayCrafter. You can close this tab."

    def save(self) -> bool:
        """File > Save: save to the project file, asking where if there is none yet.

        Returns
        -------
        bool
            True if the design was saved.
        """
        if self.model.project_path is None:
            return self.save_as()
        return self._save_to(self.model.project_path)

    def save_as(self) -> bool:
        """File > Save As: ask where to save the project, then save it there.

        Returns
        -------
        bool
            True if the design was saved.
        """
        file_path, _selected_filter = QFileDialog.getSaveFileName(
            self.window, "Save RayCrafter project", self._suggested_path(), PROJECT_FILTER
        )
        if not file_path:
            return False  # dialog cancelled
        if not file_path.lower().endswith(FILE_EXTENSION):
            file_path += FILE_EXTENSION
        return self._save_to(Path(file_path))

    def save_without_import(self) -> bool:
        """File > Save Without Original ZMX: Save As, dropping the record of the import.

        The project then keeps neither the original ZMX file nor the bench as imported, and
        the design stops being an import. The user is asked first, as this cannot be undone
        from the saved file.

        Returns
        -------
        bool
            True if the design was saved.
        """
        source = self.model.state.imported_from
        if source is None:
            return self.save_as()
        answer = QMessageBox.question(
            self.window,
            "Save without the original ZMX",
            f"The project will no longer keep {source.file_name} or the design as it was "
            "imported, so it cannot be compared with the import or imported again. "
            "Save without them?",
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if answer != QMessageBox.StandardButton.Save:
            return False
        file_path, _selected_filter = QFileDialog.getSaveFileName(
            self.window, "Save RayCrafter project", self._suggested_path(), PROJECT_FILTER
        )
        if not file_path:
            return False  # dialog cancelled
        if not file_path.lower().endswith(FILE_EXTENSION):
            file_path += FILE_EXTENSION
        return self._save_to(Path(file_path), forget_import=True)

    def _save_to(self, file_path: Path, forget_import: bool = False) -> bool:
        try:
            self.model.save_project(file_path, forget_import=forget_import)
        except Exception as error:  # show any problem (e.g. permissions) instead of crashing
            QMessageBox.critical(
                self.window, "Save failed", f"Could not save {file_path}:\n{error}"
            )
            return False
        self.update_title()
        self.remember(file_path)
        self._show_status(f"Saved {file_path}")
        return True

    # ------------------------------------------------------------------- Zemax files

    def import_zmx(self) -> None:
        """File > Import ZMX: replace the design with the system in a Zemax file."""
        if not self.ready_to_replace("importing another design"):
            return
        file_path, _selected_filter = QFileDialog.getOpenFileName(
            self.window, "Import Zemax file", self._start_folder(), ZMX_FILTER
        )
        if not file_path:
            return  # dialog cancelled
        self._load_zmx(file_path)

    def _load_zmx(self, file_path: str) -> None:
        """Import a Zemax file, first asking which configuration if it has several (#524)."""
        configuration = None
        try:
            configurations = read_configurations(read_zmx_text(file_path))
        except OSError:
            configurations = None  # the import itself says what is wrong with the file
        if configurations is not None and configurations.can_choose:
            configuration = ask_configuration(configurations, Path(file_path).name, self.window)
            if configuration is None:
                return  # cancelled
        try:
            notes = self.model.load_zmx(file_path, configuration)
        except ZmxImportError as error:
            QMessageBox.critical(
                self.window, "Import failed", f"Could not import {file_path}:\n{error}"
            )
            return
        self.show_replaced_design()
        self.remember(file_path)
        if notes:
            QMessageBox.information(
                self.window,
                "Imported with changes",
                "\n\n".join(["Some details were simplified:"] + notes),
            )
        self._show_status(f"Imported {file_path}")

    def insert_from_file(self) -> None:
        """File > Insert custom optics: the lenses of a ZMX or Optiland JSON file follow the
        pointer, and a click adds them to the design."""
        file_path, _selected_filter = QFileDialog.getOpenFileName(
            self.window, "Insert custom optics", self._start_folder(), INSERT_FILTER
        )
        if not file_path:
            return  # dialog cancelled
        try:
            part, notes = self.model.part_from_file(file_path)
        except ZmxImportError as error:
            QMessageBox.critical(
                self.window, "Insert failed", f"Could not read {file_path}:\n{error}"
            )
            return
        if notes:
            QMessageBox.information(
                self.window,
                "Read with changes",
                "\n\n".join(["Some details were simplified:"] + notes),
            )
        # Ends any other tool's placement, which would end this one as it was put away.
        self.window.tools.choose_tool(Tool.MOVE)
        self.window.start_element_placement(part.elements_at(0.0), part.name)

    def reimport_zmx(self) -> None:
        """File > Re-import Original ZMX: rebuild the design from the file it was imported from.

        Replaces only the bench (an undo step); asks first if that would lose the user's edits.
        """
        if not self.model.can_reimport_original_zmx():
            return
        if not self.window.lessons.leave_lesson("re-importing the original ZMX"):
            return
        file_name = self.model.state.imported_from.file_name
        if self.model.reimport_would_lose_edits():
            answer = QMessageBox.question(
                self.window,
                "Re-import Original ZMX",
                f"Your changes to this design since it was imported from {file_name} will be "
                "lost. Re-import anyway?",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        try:
            notes = self.model.reimport_original_zmx(discard_changes=True)
        except ZmxImportError as error:
            QMessageBox.critical(
                self.window, "Re-import failed", f"Could not re-import {file_name}:\n{error}"
            )
            return
        # Not show_replaced_design, which treats the result as a fresh, saved design: this is
        # an edit of the bench, already recorded by the model as an undo step.
        self.window.show_new_design()
        self.update_title()
        if notes:
            QMessageBox.information(
                self.window,
                "Imported with changes",
                "\n\n".join(["Some details were simplified:"] + notes),
            )
        self._show_status(f"Re-imported {file_name}")

    def export_zmx(self) -> bool:
        """File > Export > Export ZMX: write the system as a Zemax file (the design stays unsaved).

        Returns
        -------
        bool
            True if the file was written.
        """
        suggested = Path(self._suggested_path()).with_suffix(".zmx")
        file_path, _selected_filter = QFileDialog.getSaveFileName(
            self.window, "Export Zemax file", str(suggested), ZMX_FILTER
        )
        if not file_path:
            return False  # dialog cancelled
        if not file_path.lower().endswith(".zmx"):
            file_path += ".zmx"
        try:
            left_out = self.model.save_zmx(file_path)
        except Exception as error:  # show any export problem instead of crashing the GUI
            QMessageBox.critical(
                self.window, "Export failed", f"Could not export {file_path}:\n{error}"
            )
            return False
        self._show_status(f"Exported {file_path}")
        if left_out:
            QMessageBox.information(
                self.window, "Exported with parts left out", left_out_message(left_out)
            )
        return True

    def export_svg(self) -> None:
        """File > Export > Export SVG: choose graphs and write each as an SVG file."""
        if self.svg_process is None:
            self.svg_process = ReportProcess()
        SvgExportDialog(self.window, self.svg_process.write_svgs).exec()

    def stop(self) -> None:
        """Stop the process that writes SVG files, if one was started (the window is closing)."""
        if self.svg_process is not None:
            self.svg_process.close()
            self.svg_process = None

    # ------------------------------------------------------------------- CAD files

    def export_step(self) -> bool:
        """File > Export > Export STEP: write the lenses' shapes for a CAD tool.

        Returns
        -------
        bool
            True if the file was written.
        """
        if not step_available():  # offer the library before asking anything
            offer_cad_install(self.window)
            return False
        ray_rings = StepExportDialog.ask(self.window, self.step_ray_rings)
        if ray_rings is None:
            return False  # dialog cancelled
        self.step_ray_rings = ray_rings
        suggested = Path(self._suggested_path()).with_suffix(STEP_SUFFIXES[0])
        file_path, _selected_filter = QFileDialog.getSaveFileName(
            self.window, "Export STEP file", str(suggested), STEP_FILTER
        )
        if not file_path:
            return False  # dialog cancelled
        if not file_path.lower().endswith(STEP_SUFFIXES):
            file_path += STEP_SUFFIXES[0]

        # The first export of a session loads the CAD library, which takes some seconds.
        self._show_status("Writing the STEP file...")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QApplication.processEvents()
        failure: str | None = None
        try:
            export = self.model.save_step(file_path, ray_rings)
        except StepExportError as error:
            failure = str(error)
        except Exception as error:  # show any kernel problem instead of crashing the GUI
            failure = f"Could not export {file_path}:\n{error}"
        finally:
            QApplication.restoreOverrideCursor()
        if failure is not None:
            self.window.statusBar().clearMessage()
            QMessageBox.critical(self.window, "Export failed", failure)
            return False
        if export.left_out:
            QMessageBox.information(
                self.window,
                "Exported without some parts",
                "\n\n".join(export.left_out),
            )
        self._show_status(f"Exported {export.file_path}")
        return True

    # ---------------------------------------------------------------------- helpers

    def update_title(self) -> None:
        """Show the project's name in the title bar, marked if there are unsaved changes.

        For an imported design the title also names the Zemax file and says whether the
        design has been changed since, e.g. "Untitled (imported from lens.zmx, modified)".
        Comparing designs is too slow for every drag event, so the window calls this once a
        change is complete.
        """
        project_path = self.model.project_path
        name = project_path.name if project_path is not None else UNTITLED_NAME
        shown_name = name.removesuffix(".raycrafter")  # the name in the plot has no extension
        state = self.model.state
        if state.imported_from is not None:
            modified = ", modified" if state.modified_since_import() else ""
            imported = f" (imported from {state.imported_from.file_name}{modified})"
            name += imported
            shown_name += imported
        # "[*]" is where Qt shows the modified mark (an asterisk; a dot in the close button
        # on macOS).
        self.window.setWindowTitle(f"{name}[*] - RayCrafter")
        self.window.setWindowModified(self.model.has_unsaved_changes())
        # The side view shows the name in its top-right corner; on macOS ``TitleTextHider``
        # keeps the system's own title hidden.
        edited = " (edited)" if self.model.has_unsaved_changes() else ""
        self.window.side_view.document_name.set_name(shown_name + edited)
        if self.save_without_import_action is not None:
            self.save_without_import_action.setEnabled(self.model.state.imported_from is not None)
        if self.reimport_zmx_action is not None:
            self.reimport_zmx_action.setEnabled(self.model.can_reimport_original_zmx())

    def show_replaced_design(self, counts_as_saved: bool = True) -> None:
        """Redraw for a design that has just taken the place of the one on the bench, as New,
        Open and Import do (see ``MainWindow.show_replaced_design``)."""
        self.window.lock_focus_released = False  # that was for the design before
        if self.window.lock_focus_set_by_example:  # likewise: it would move this one's image plane
            self.window.lock_focus_button.setChecked(False)
        self.window.aberrations.forget_lens()  # its lens was in the design before
        self.window.docked.frame_next_scene()  # the camera was placed for the design before
        self.window.side_view.zoom.fit()  # likewise what was zoomed in on
        self.window.side_view.section_switch.show_opened(self.model.state)
        self.window.show_replaced_design(counts_as_saved=counts_as_saved)
        self.update_title()

    def remember(self, file_path: str | Path) -> None:
        """Put a file just used at the top of Open Recent."""
        recent_files.add_recent_file(file_path)
        # Not only when File opens: an empty submenu is greyed out until it is refilled.
        self.update_recent_menu()

    def _show_status(self, message: str) -> None:
        self.window.statusBar().showMessage(message, STATUS_MESSAGE_MS)

    def _start_folder(self) -> str:
        """The folder of the current project, where the file dialogs open."""
        project_path = self.model.project_path
        return str(project_path.parent) if project_path is not None else ""

    def _suggested_path(self) -> str:
        """The project file's path, or a name based on the imported file, for Save As."""
        if self.model.project_path is not None:
            return str(self.model.project_path)
        source = self.model.state.imported_from
        stem = Path(source.file_name).stem if source is not None else "lens_system"
        return stem + FILE_EXTENSION
