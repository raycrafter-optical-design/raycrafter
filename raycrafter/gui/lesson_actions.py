"""Help > Guided examples: the lessons, played in the web browser with the window following
(#92).

``LessonActions`` serves the lessons (``raycrafter.lessons.server``) and opens their list in
the web browser. When the lesson page asks for a step, the window puts that step's design on
the bench (``raycrafter.lessons.session``), shows the plots the step names, and switches on
its teaching overlays. Ending the lesson, or quitting, puts the student's own design, plots
and overlays back. The server answers from its own thread, so its requests reach the window
through Qt signals.
"""

from __future__ import annotations

import webbrowser
from typing import TYPE_CHECKING

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import QMessageBox

from raycrafter.lessons.server import LessonServer
from raycrafter.lessons.session import LessonSession

if TYPE_CHECKING:
    from raycrafter.gui.main_window import MainWindow

STATUS_MESSAGE_MS = 5000


def show_plots(window: MainWindow, kinds: tuple[str, ...]) -> None:
    """Bring the tabs of these plots (``figures.PLOT_KINDS``) to the front; where two are
    in one tab widget, the first named wins. The ray diagram is always shown."""
    panels = {
        "spot_diagram": window.spot_panel,
        "through_focus": window.through_focus_panel,
        "focal_rays": window.focal_rays_panel,
        "detector": window.detector_panel,
        "mtf": window.mtf_panel,
        "ray_fan": window.ray_fan_panel,
        "footprint": window.footprint_panel,
        "rms_vs_field": window.rms_vs_field_panel,
        "field_curvature": window.field_curvature_panel,
        "grid_distortion": window.distortion_panel,
        "distortion": window.distortion_panel,
        "back_aperture": window.back_aperture_panel,
        "pupil_walk": window.back_aperture_panel,
    }
    window.show_in_bottom_right(window.field_tabs)
    for kind in reversed(kinds):
        panel = panels.get(kind)
        if panel is not None:
            for tabs in window.analysis_tab_widgets():
                if tabs.indexOf(panel) >= 0:
                    tabs.setCurrentWidget(panel)


class LessonActions(QObject):
    """Plays lessons on ``window``.

    Parameters
    ----------
    window : MainWindow
        The window whose bench follows the lesson.
    """

    step_requested = pyqtSignal(str, int)
    end_requested = pyqtSignal()

    def __init__(self, window: MainWindow) -> None:
        super().__init__(window)
        self.window = window
        self.session = LessonSession()
        self.server: LessonServer | None = None
        self._tabs_before: list | None = None  # what to show again when the lesson ends
        self._overlays_before: set[str] | None = None
        self.step_requested.connect(self.show_step)
        self.end_requested.connect(self.end_lesson)

    def open_lessons(self) -> None:
        """Help > Guided examples: open the list of lessons in the web browser."""
        if self.server is None:
            server = LessonServer(self.step_requested.emit, self.end_requested.emit)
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
        window = self.window
        if window.is_dragging():
            return  # the page can ask again; a drag must not be cut short
        first_step = not self.session.active
        if first_step:
            self._tabs_before = [tabs.currentWidget() for tabs in window.analysis_tab_widgets()]
            self._overlays_before = set(window.side_view.teaching.groups_shown)
        try:
            self.session.show_step(window.model, name, number)
        except (ValueError, IndexError) as error:
            self._say(str(error))
            return
        lesson = self.session.lesson
        assert lesson is not None  # set by show_step
        step = lesson.steps[number - 1]
        window.show_replaced_design(counts_as_saved=True)
        show_plots(window, step.step.plots)
        window.set_teaching_groups(set(step.step.overlays))
        window.files.update_title()
        prefix = "Lesson started (your design is set aside): " if first_step else ""
        self._say(f"{prefix}{lesson.title}, step {number}: {step.title}")

    def end_lesson(self) -> None:
        """Put the student's own design, plots and overlays back."""
        if not self.session.active:
            return
        window = self.window
        self.session.end(window.model)
        window.show_replaced_design()
        if self._tabs_before is not None:
            for tabs, shown in zip(window.analysis_tab_widgets(), self._tabs_before):
                tabs.setCurrentWidget(shown)
        window.set_teaching_groups(self._overlays_before or set())
        window.files.update_title()
        self._say("Lesson ended: your own design is back")

    def stop(self) -> None:
        """When the window closes: end any lesson and stop serving."""
        self.end_lesson()
        if self.server is not None:
            self.server.stop()
            self.server = None

    def _say(self, message: str) -> None:
        self.window.statusBar().showMessage(message, STATUS_MESSAGE_MS)
