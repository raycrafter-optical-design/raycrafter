"""Help > Optics tutorials: the lessons, played in the web browser with the window following
(#92).

``LessonActions`` serves the lessons (``raycrafter.lessons.server``) and opens their list in
the web browser. When the lesson page asks for a step, the window puts that step's design on
the bench (``raycrafter.lessons.session``), shows the plots the step names (switching the
analysis mode if the one in use cannot show them all at once), switches on its
teaching overlays, and switches "Lock focus" off. Ending the lesson puts the student's own
design, analysis mode, plots, overlays and "Lock focus" back; so does quitting, or starting or opening a
design from the File menu, which then acts on the student's own. A design an agent opens ends the
lesson too, and takes the place of the student's own (``agent_link``). A step's bench that the
student has saved to a file of their own, and changed since, is asked about before it is left.
The server answers from its own thread, so its requests reach the window through Qt signals;
they are ignored while a dialog is open.

The page's "Switch to RayCrafter" button brings the window to the front, and "Switch to
lesson" in the window's lesson bar goes back to the browser (``window_switching``).
"""

from __future__ import annotations

import webbrowser
from typing import TYPE_CHECKING

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import QApplication, QMessageBox

from raycrafter.gui import window_switching
from raycrafter.gui.analysis_modes import Mode, mode_for_plots
from raycrafter.gui.lesson_bar import LessonBar
from raycrafter.lessons.server import LessonCallbacks, LessonServer
from raycrafter.lessons.session import LessonSession

if TYPE_CHECKING:
    from raycrafter.gui.main_window import MainWindow

STATUS_MESSAGE_MS = 5000


def show_plots(window: MainWindow, kinds: tuple[str, ...]) -> None:
    """Bring the tabs of these plots (``figures.PLOT_KINDS``) to the front; where two are
    in one tab widget, the first named wins. The ray diagram is always shown.

    The one time the analysis mode switches for the user: to one that shows every plot named,
    if the mode in use does not (``analysis_modes.mode_for_plots``).
    """
    panels = {
        "spot_diagram": window.spot_panel,
        "through_focus": window.through_focus_panel,
        "focal_rays": window.focal_rays_panel,
        "detector": window.detector_panel,
        "mtf": window.mtf_panel,
        "ray_fan": window.ray_fan_panel,
        "footprint": window.footprint_panel,
        "footprint_diagram": window.footprint_diagram_panel,
        "rms_vs_field": window.quality_panel,
        "vignetting": window.vignetting_panel,
        "psf": window.psf_panel,
        "two_photon": window.two_photon_panel,
        "two_photon_scan": window.two_photon_panel,
        "wavefront_vs_field": window.quality_panel,
        "scan_map": window.scan_map_panel,
        "opd_fan": window.opd_fan_panel,
        "wavefront_map": window.wavefront_map_panel,
        "zernike": window.zernike_panel,
        "field_curvature": window.curvature_panel,
        "grid_distortion": window.footprint_panel,
        "distortion": window.distortion_panel,
        "back_aperture": window.back_aperture_panel,
        "pupil_walk": window.back_aperture_panel,
    }
    window.show_in_bottom_right(window.right_tabs)
    keys = [window.panes.key_of[panels[kind]] for kind in kinds if kind in panels]
    greyed = frozenset(mode for mode in Mode if window.panes.mode_reason(mode))
    window.set_analysis_mode(mode_for_plots(keys, window.panes.mode, greyed))
    for kind in reversed(kinds):
        panel = panels.get(kind)
        if panel is not None:
            window.show_tab(panel)  # if the analysis mode shows it


class LessonActions(QObject):
    """Plays lessons on ``window``.

    Parameters
    ----------
    window : MainWindow
        The window whose bench follows the lesson.

    Attributes
    ----------
    bar : LessonBar
        Shown in the window while a lesson is on; the window puts it in its layout.
    """

    step_requested = pyqtSignal(str, int)  # load a step's design
    open_requested = pyqtSignal(str, int)  # load it unless it is already on the bench
    switch_requested = pyqtSignal(str, int)  # that, and bring the window forward
    end_requested = pyqtSignal()

    def __init__(self, window: MainWindow) -> None:
        super().__init__(window)
        self.window = window
        self.session = LessonSession()
        self.server: LessonServer | None = None
        self.browser: str | int | None = None  # the program the lesson page was last in
        self.bar = LessonBar()
        self.bar.switch_button.clicked.connect(self.switch_to_lesson)
        self._tabs_before: list | None = None  # what to show again when the lesson ends
        self._mode_before: Mode | None = None
        self._overlays_before: set[str] | None = None
        self._lock_focus_before = False
        self._ended_lesson: str | None = None  # whose page may still ask to switch to us
        self.step_requested.connect(self.show_step)
        self.open_requested.connect(self.open_step)
        self.switch_requested.connect(self.switch_to_app)
        self.end_requested.connect(self.end_from_page)

    def open_lessons(self) -> None:
        """Help > Optics tutorials: open the list of lessons in the web browser."""
        if self.server is None:
            callbacks = LessonCallbacks(
                load_step=self.step_requested.emit,
                open_step=self.open_requested.emit,
                show_app=self.switch_requested.emit,
                end_lesson=self.end_requested.emit,
            )
            server = LessonServer(callbacks)
            try:
                server.start()
            except OSError as error:  # e.g. no local port can be opened
                QMessageBox.critical(
                    self.window, "Lessons", f"Could not start the lessons:\n{error}"
                )
                return
            self.server = server
        webbrowser.open(self.server.url)
        self._say(f"Lessons opened at {self.server.url}")

    def show_step(self, name: str, number: int) -> None:
        """Put a lesson step on the bench, with its plots and overlays."""
        self._note_browser()
        window = self.window
        if window.is_dragging() or QApplication.activeModalWidget() is not None:
            return  # the page can ask again; a drag or a question must not be cut short
        if not self._may_leave_the_bench("changing the lesson step"):
            return
        first_step = not self.session.active
        if first_step:
            self._tabs_before = [tabs.currentWidget() for tabs in window.analysis_tab_widgets()]
            self._mode_before = window.panes.mode
            self._overlays_before = set(window.side_view.teaching.groups_shown)
            self._lock_focus_before = window.lock_focus_button.isChecked()
        try:
            self.session.show_step(window.model, name, number)
        except (ValueError, IndexError) as error:
            self._say(str(error))
            return
        lesson = self.session.lesson
        assert lesson is not None  # set by show_step
        step = lesson.steps[number - 1]
        self._ended_lesson = None
        window.lock_focus_button.setChecked(False)  # a step shows as the lesson gives it
        window.lock_focus_released = False  # nor is it to come back during the lesson
        window.docked.frame_next_scene()  # the step's design, not the one before
        window.side_view.zoom.fit()
        window.show_replaced_design(counts_as_saved=True)
        show_plots(window, step.step.plots)
        window.set_teaching_groups(set(step.step.overlays))
        window.files.update_title()
        self.bar.show_step(lesson.title, number, len(lesson.steps), step.title)
        prefix = "Lesson started (your design is set aside): " if first_step else ""
        self._say(f"{prefix}{lesson.title}, step {number}: {step.title}")

    def open_step(self, name: str, number: int) -> None:
        """Put a step on the bench unless it is there already, keeping the student's edits."""
        if self.session.is_showing(self.window.model, name, number):
            self._note_browser()
        else:
            self.show_step(name, number)

    def switch_to_app(self, name: str, number: int) -> None:
        """The page's "Switch to RayCrafter": the step on the bench, and the window in front.
        After "End lesson" it only brings the window forward."""
        if self.session.active or name != self._ended_lesson:
            self.open_step(name, number)
        window_switching.bring_to_front(self.window)

    def switch_to_lesson(self) -> None:
        """Go to the lesson's page: back to the browser it is open in, or open it again."""
        lesson = self.session.lesson
        if lesson is None or self.server is None:
            return
        if self.server.page_is_open(lesson.name) and self.browser is not None:
            if window_switching.switch_to_program(self.browser):
                return
        webbrowser.open(self.server.lesson_url(lesson.name))

    def end_from_page(self) -> None:
        """The page's "End lesson"."""
        if QApplication.activeModalWidget() is None:
            self.leave_lesson("ending the lesson")

    def leave_lesson(self, action_text: str) -> bool:
        """End any lesson, first asking about a saved copy of its bench with changes.

        False if the user chose to stay (``action_text`` says what was about to happen).
        """
        if not self._may_leave_the_bench(action_text):
            return False
        self.end_lesson()
        return True

    def _may_leave_the_bench(self, action_text: str) -> bool:
        """True unless a lesson's bench that the student saved to a file has changes since,
        and they choose to stay. A step's own bench has no file, and is simply replaced."""
        if not self.session.active or self.window.model.project_path is None:
            return True
        return self.window.files.confirm_discard_changes(action_text)

    def end_lesson(self, bring_back_design: bool = True) -> None:
        """Put the student's own design, plots, overlays and "Lock focus" back; all but the
        design if ``bring_back_design`` is False, as when an agent has just put another one on
        the bench (#531)."""
        if not self.session.active:
            return
        window = self.window
        assert self.session.lesson is not None
        self._ended_lesson = self.session.lesson.name
        window.lock_focus_button.setChecked(False)  # not to move the lesson's image plane
        self.session.end(window.model, bring_back_design)
        self.bar.hide()
        window.docked.frame_next_scene()  # not the lesson's design any more
        window.side_view.zoom.fit()
        window.show_replaced_design()
        if self._mode_before is not None:
            window.set_analysis_mode(self._mode_before)
        if self._tabs_before is not None:
            for shown in self._tabs_before:
                window.show_tab(shown)
        window.set_teaching_groups(self._overlays_before or set())
        window.lock_focus_button.setChecked(self._lock_focus_before)
        window.files.update_title()
        self._say(
            "Lesson ended: your own design is back"
            if bring_back_design
            else "Lesson ended: another design was opened"
        )

    def stop(self) -> None:
        """When the window closes: end any lesson and stop serving."""
        self.end_lesson()
        if self.server is not None:
            self.server.stop()
            self.server = None

    def _note_browser(self) -> None:
        """A page has just asked for something, so what is in front is likely its browser."""
        self.browser = window_switching.frontmost_other_program() or self.browser

    def _say(self, message: str) -> None:
        self.window.statusBar().showMessage(message, STATUS_MESSAGE_MS)
