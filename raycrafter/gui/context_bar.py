"""The context bar: the strip across the top of the main window whose controls follow the tool.

As in a graphics editor, the bar shows the settings of the active tool (``show_page``), e.g.
the focal length and diameter of the next paraxial lens, or of the selected paraxial lens, and
the "Aberrations" button that shows its aberrations beside the side view (#323,
``gui.aberration_actions``).

On macOS the bar is drawn in the window's title bar, as Affinity Photo does
(``put_in_title_bar``); a press on an empty part of it moves the window, as the title bar
would. The bar keeps clear of the window buttons (red, yellow, green) at its left end. macOS
would draw the window title over the bar's controls, so the title is hidden there
(``TitleTextHider``); the side view shows the document's name instead.

A toolbar that is too narrow hides whatever is furthest right. So the
bar gives way in a set order instead (``ContextBar.fit_to_width``): the document's name is
shortened, and left out if there is hardly room for it; then the named designs' controls
collapse to one button. The tool's settings always stay.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import sys
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from raycrafter.gui.side_view import SideView

from PyQt6.QtCore import QEvent, QObject, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QGuiApplication, QPainter, QResizeEvent
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QSizePolicy,
    QStackedWidget,
    QToolBar,
    QToolButton,
    QWidget,
)

from raycrafter.gui.aperture_settings import ApertureSettings
from raycrafter.gui.bar_controls import BOX_HEIGHT_PX, RIGHT_ALIGNED, group, page_row
from raycrafter.gui.collar_settings import CollarSettings
from raycrafter.gui.cube_settings import CubeSettings
from raycrafter.gui.detector_settings import DetectorSettings
from raycrafter.gui.field_settings import FieldSettings
from raycrafter.gui.image_surface_view import ImageRadiusControl
from raycrafter.gui.instrument_settings import InstrumentSettings
from raycrafter.gui.lens_coating_settings import LensCoatingSettings
from raycrafter.gui.lens_turn_settings import LensTurnSettings
from raycrafter.gui.medium_settings import MediumSettings
from raycrafter.gui.mirror_settings import MirrorSettings
from raycrafter.gui.obstruction_settings import ObstructionSettings
from raycrafter.gui.plate_tilt_settings import PlateTiltSettings
from raycrafter.gui.polarisation_settings import PolarisationPlateSettings
from raycrafter.gui.scaled_slider import ScaledSlider
from raycrafter.gui.scanner_settings import ScannerSettings
from raycrafter.gui.side_readouts import draw_grid
from raycrafter.gui.style import MEDALLION_BUTTON_SIZE_PX
from raycrafter.gui.tool_icons import ITALIC_F, focal_sign_icon
from raycrafter.gui.tool_palette import PLATE_TOOLS, Tool
from raycrafter.gui.window_settings import WindowSettings

BAR_HEIGHT_PX = 52
# The paraxial lens's boxes: three characters wider than usual, so that "-1000.0 mm" fits in
# Linux's wider serif too.
PARAXIAL_BOX_WIDTH_PX = 124
WINDOW_BUTTONS_WIDTH_PX = 78  # room left at the bar's left end for the macOS window buttons
FOCAL_LENGTH_LIMIT_MM = 9999.9  # the box takes any focal length up to this, either sign
DIAMETER_LIMIT_MM = 9999.9
# The sliders' ends and power laws: 0 to 250 mm takes 40% of the focal length slider, and
# 0 to 50 mm takes 59% of the diameter slider (see raycrafter.gui.scaled_slider).
FOCAL_LENGTH_SLIDER_MAXIMUM_MM = 1000.0
FOCAL_LENGTH_SLIDER_EXPONENT = 1.5
DIAMETER_SLIDER_MAXIMUM_MM = 100.0
DIAMETER_SLIDER_EXPONENT = 1.3
ABERRATIONS_TOOLTIP = "Show or hide the aberrations panel"

# Qt 6.9 added Qt::ExpandedClientAreaHint, which lets the window's content extend under the
# title bar. PyQt6 has no name for it yet: it reuses the bit of the obsolete
# MaximizeUsingFullscreenGeometryHint, so that name is used for it here.
EXPANDED_CLIENT_AREA_HINT = Qt.WindowType.MaximizeUsingFullscreenGeometryHint


NS_WINDOW_TITLE_HIDDEN = 1  # NSWindowTitleVisibility.hidden


def hide_title_text(window: QMainWindow) -> None:
    """On macOS, stop the system drawing the window title (it would cover the bar's controls).

    The title itself is kept, for the Dock, the Window menu and Mission Control. Qt has no
    setting for this, so the native window's ``titleVisibility`` is set through the
    Objective-C runtime. The setting belongs to one native window, and does not last:
    ``TitleTextHider`` applies it again whenever that may be needed.
    """
    # Only on the native macOS platform: elsewhere (e.g. the off-screen platform the tests
    # use) winId() is not an NSView, and sending it a message would crash.
    if QGuiApplication.platformName() != "cocoa":
        return
    objc_library_path = ctypes.util.find_library("objc")
    if objc_library_path is None:
        return
    objc = ctypes.cdll.LoadLibrary(objc_library_path)
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    # objc_msgSend is called through prototypes of the exact argument types each message
    # takes: on Apple silicon a call with the wrong prototype passes its arguments wrongly.
    message_send_address = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
    if message_send_address is None:
        return
    send_no_argument = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
        message_send_address
    )
    send_integer = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long)(
        message_send_address
    )
    native_view = int(window.winId())  # on macOS, the window's NSView
    native_window = send_no_argument(native_view, objc.sel_registerName(b"window"))
    if native_window:
        send_integer(
            native_window, objc.sel_registerName(b"setTitleVisibility:"), NS_WINDOW_TITLE_HIDDEN
        )


class TitleTextHider(QObject):
    """Event filter: keeps macOS's title text hidden for as long as the window lives.

    Hiding it once is not enough. Qt replaces the native window when the first OpenGL widget
    (the 3D view) goes into it, and the new one shows its title; a change of title has brought
    it back too. So it is hidden again after every event of ``EVENTS``. This is the only place
    that hides it: add an event here rather than a call elsewhere.
    """

    EVENTS = (
        QEvent.Type.Show,
        QEvent.Type.WinIdChange,  # a new native window
        QEvent.Type.WindowTitleChange,
        QEvent.Type.ModifiedChange,
        QEvent.Type.WindowStateChange,
    )

    def __init__(self, window: QMainWindow) -> None:
        super().__init__(window)
        # Later, not during the event: the new native window may not hold the view yet.
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(lambda: hide_title_text(window))

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Hide the title once Qt has finished with the event; pass the event on."""
        if event.type() in self.EVENTS:
            self.timer.start(0)
        return False


def put_in_title_bar(window: QMainWindow) -> None:
    """On macOS, extend the window's content under its title bar, so the bar sits there.

    Call before the window is shown. Elsewhere this does nothing and the bar is an ordinary
    toolbar under the title bar.
    """
    if sys.platform != "darwin":
        return
    window.setWindowFlag(EXPANDED_CLIENT_AREA_HINT, True)
    window.setWindowFlag(Qt.WindowType.NoTitleBarBackgroundHint, True)
    # Qt would otherwise push the content back down out of the title bar (its "safe area").
    window.setAttribute(Qt.WidgetAttribute.WA_ContentsMarginsRespectsSafeArea, False)
    window.installEventFilter(TitleTextHider(window))


class TitleBarDragger(QObject):
    """Event filter: a press on the bar's empty space moves the window, as a title bar does.

    With the content under the title bar, Qt receives every click there, so macOS never sees
    one with which to move the window. ``startSystemMove`` hands the drag to the system. A
    double-click zooms the window, as double-clicking a title bar does.
    """

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Start a window move on a left press; zoom on a double-click; pass on the rest."""
        if not isinstance(watched, QWidget):
            return False
        window = watched.window()
        if (
            event.type() == QEvent.Type.MouseButtonPress
            and event.button() == Qt.MouseButton.LeftButton
        ):
            window.windowHandle().startSystemMove()
            return True
        if event.type() == QEvent.Type.MouseButtonDblClick:
            if window.isMaximized():
                window.showNormal()
            else:
                window.showMaximized()
            return True
        return False


class CollapsibleWidget(Protocol):
    """A widget of the bar that can be drawn narrower when the bar is short of room."""

    def width_when(self, compact: bool) -> int:
        """The width it would take, collapsed or not (px)."""

    def set_compact(self, compact: bool) -> None:
        """Collapse it, or draw it in full."""


def _forget_old_size_hints(hidden: QWidget) -> None:
    """Measure a hidden widget's contents afresh.

    A hidden widget ignores its layout requests, so the sizes Qt has cached for it and what
    holds it stay as they were. The bar would then keep the tool's settings behind >> because
    of a width they no longer have (#640).
    """
    # Children before their parents, whose sizes are made of theirs
    for widget in reversed([hidden, *hidden.findChildren(QWidget)]):
        widget.updateGeometry()


class ContextBar(QToolBar):
    """The tool's settings on the left, the document name on the right.

    Parameters
    ----------
    parent : QWidget, optional
        The main window.

    Signals
    -------
    paraxial_changed(float, float)
        The paraxial focal length or diameter was changed by the user (mm; f may be 0).
    aperture_changed(object)
        The user set the selected aperture's diameter (mm), or opened it (None).
    aperture_rectangle_changed(float, float)
        The user set the selected aperture's width and height (mm).
    aperture_drag_finished
        The aperture slider's handle was released.
    """

    paraxial_changed = pyqtSignal(float, float)
    aperture_changed = pyqtSignal(object)
    aperture_rectangle_changed = pyqtSignal(float, float)
    aperture_drag_finished = pyqtSignal()
    paraxial_drag_finished = pyqtSignal()

    bench: SideView | None = None

    def paintEvent(self, event) -> None:
        """Continue the optical grid under the controls."""
        if self.bench is not None and self.bench.isVisible():
            draw_grid(
                QPainter(self),
                self.rect(),
                self.bench.grid_origin(self),
                self.bench.grid_cell_px(),
            )
        else:
            super().paintEvent(event)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Context", parent)
        self.setObjectName("contextBar")  # styled in raycrafter.gui.style
        self.setMovable(False)
        self.setFixedHeight(BAR_HEIGHT_PX)
        self.toggleViewAction().setVisible(False)  # no right-click menu offering to hide it

        self.dragger = TitleBarDragger(self)
        self.installEventFilter(self.dragger)  # the gaps between the bar's widgets
        if sys.platform == "darwin":
            window_buttons_room = QWidget()
            window_buttons_room.setFixedWidth(WINDOW_BUTTONS_WIDTH_PX)
            window_buttons_room.installEventFilter(self.dragger)
            self.addWidget(window_buttons_room)

        # One page of controls per tool; tools without settings share the empty page.
        self.pages = QStackedWidget()
        self.empty_page = self._new_page()
        self.paraxial_page = self._build_paraxial_page()
        self.aperture_page = self._build_aperture_page()
        self.detector_page = self._build_detector_page()
        self.image_page = self._build_image_page()
        self.mirror_page = self._build_mirror_page()
        self.scanner_page = self._new_page()
        self.scanner_settings = ScannerSettings()  # a catalogue scanner's (#451)
        self.scanner_page.addWidget(self.scanner_settings)
        self.obstruction_page = self._new_page()
        self.obstruction_settings = ObstructionSettings()  # an obstruction's (#374)
        self.obstruction_page.addWidget(self.obstruction_settings)
        self.window_page = self._new_page()
        self.window_settings = WindowSettings()  # a window's, selected or being placed
        self.window_page.addWidget(self.window_settings)
        self.cube_page = self._new_page()
        self.cube_settings = CubeSettings()  # a beam splitter cube's (#592)
        self.cube_page.addWidget(self.cube_settings)
        self.polarisation_page = self._new_page()
        self.polarisation_settings = PolarisationPlateSettings()  # a wave plate's (#592)
        self.polarisation_page.addWidget(self.polarisation_settings)
        self.collar_page = self._new_page()
        self.collar_settings = CollarSettings()  # an objective's correction collar
        self.collar_page.addWidget(self.collar_settings)
        self.medium_page = self._new_page()
        self.medium_settings = MediumSettings()  # the next medium, or a selected gap's
        self.medium_page.addWidget(self.medium_settings)
        self.instrument_page = self._new_page()
        self.instrument_settings = InstrumentSettings()  # a selected instrument's (#377)
        self.instrument_page.addWidget(self.instrument_settings)
        self.lens_turn_page = self._new_page()
        self.lens_turn_settings = LensTurnSettings()  # a cylindrical or rectangular lens's (#365)
        self.lens_turn_page.addWidget(self.lens_turn_settings)
        self.rectangle_tilt_settings = PlateTiltSettings()  # a rectangular flat plate's (#438)
        keep_room = self.rectangle_tilt_settings.sizePolicy()
        keep_room.setRetainSizeWhenHidden(True)
        self.rectangle_tilt_settings.setSizePolicy(keep_room)
        self.lens_turn_page.addWidget(self.rectangle_tilt_settings)
        self.lens_turn_coating_settings = LensCoatingSettings()
        self.lens_turn_page.addWidget(self.lens_turn_coating_settings)
        self.plate_tilt_page = self._new_page()
        self.plate_tilt_settings = PlateTiltSettings("Plate")  # a flat plate's, not a window (#425)
        self.plate_tilt_page.addWidget(self.plate_tilt_settings)
        self.plate_coating_settings = LensCoatingSettings()
        self.plate_tilt_page.addWidget(self.plate_coating_settings)
        self.lens_coating_page = self._new_page()  # any other lens of unknown coating (#316)
        self.lens_coating_page.addWidget(QLabel("Lens"))
        self.lens_coating_settings = LensCoatingSettings()
        self.lens_coating_page.addWidget(self.lens_coating_settings)
        self.all_lens_coating_settings = (
            self.lens_turn_coating_settings,
            self.plate_coating_settings,
            self.lens_coating_settings,
        )
        self.field_settings: FieldSettings | None = None  # see add_field_page
        self.page_of_tool: dict[Tool, QWidget] = {
            Tool.ADD_MIRROR: self.mirror_page.parentWidget(),
            Tool.ADD_SCANNER: self.scanner_page.parentWidget(),
            Tool.ADD_OBSTRUCTION: self.obstruction_page.parentWidget(),
            Tool.ADD_WINDOW: self.window_page.parentWidget(),
            Tool.ADD_BEAM_SPLITTER_CUBE: self.cube_page.parentWidget(),
            **dict.fromkeys(PLATE_TOOLS, self.polarisation_page.parentWidget()),
            Tool.ADD_MEDIUM: self.medium_page.parentWidget(),
            Tool.ADD_PARAXIAL_LENS: self.paraxial_page.parentWidget(),
        }
        self.addWidget(self.pages)
        self.pages.currentChanged.connect(lambda _row: self._fit_to_current_page())
        self._fit_to_current_page()

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        spacer.installEventFilter(self.dragger)
        self.addWidget(spacer)

        self.collapsible: CollapsibleWidget | None = None  # see add_design_bar
        self.collapsible_action: QAction | None = None
        self._fitted: tuple | None = None  # what the bar was last fitted to (fit_to_width)

    # ------------------------------------------------------------------ pages

    def _new_page(self) -> QHBoxLayout:
        """Add an empty page to the stack; return its layout, to fill with controls."""
        page = QWidget()
        page.installEventFilter(self.dragger)  # its empty space moves the window too
        layout = page_row(page)
        layout.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.pages.addWidget(page)
        return layout

    def _build_paraxial_page(self) -> QHBoxLayout:
        """A sign button, then the focal length and the diameter, each a slider and a box."""
        layout = self._new_page()
        self.sign_button = QToolButton()
        self.sign_button.setObjectName("signButton")
        self.sign_button.setIcon(focal_sign_icon())
        self.sign_button.setIconSize(QSize(MEDALLION_BUTTON_SIZE_PX, MEDALLION_BUTTON_SIZE_PX))
        self.sign_button.setToolTip("Change the sign of the focal length")
        layout.addWidget(self.sign_button)

        focal_length_label = QLabel(f"{ITALIC_F} =")
        focal_length_label.setObjectName("italicF")
        self.focal_length = ScaledSlider(
            FOCAL_LENGTH_SLIDER_MAXIMUM_MM,
            FOCAL_LENGTH_SLIDER_EXPONENT,
            (-FOCAL_LENGTH_LIMIT_MM, FOCAL_LENGTH_LIMIT_MM),
            signed=True,
            box_width_px=PARAXIAL_BOX_WIDTH_PX,
        )
        self.focal_length.setToolTip("Focal length of the paraxial (ideal thin) lens")
        layout.addWidget(group(focal_length_label, self.focal_length))

        diameter_label = QLabel("Ø =")  # the diameter sign
        diameter_label.setObjectName("diameterSign")
        self.diameter = ScaledSlider(
            DIAMETER_SLIDER_MAXIMUM_MM,
            DIAMETER_SLIDER_EXPONENT,
            (0.1, DIAMETER_LIMIT_MM),
            box_width_px=PARAXIAL_BOX_WIDTH_PX,
        )
        self.diameter.setToolTip("Clear diameter of the paraxial lens")
        layout.addWidget(group(diameter_label, self.diameter))
        for slider in (self.focal_length, self.diameter):
            slider.box.setFixedHeight(BOX_HEIGHT_PX)
            slider.box.setAlignment(RIGHT_ALIGNED)

        self.sign_button.clicked.connect(self._change_focal_length_sign)
        self.focal_length.value_changed.connect(lambda _value: self._emit_paraxial_changed())
        self.diameter.value_changed.connect(lambda _value: self._emit_paraxial_changed())
        self.focal_length.drag_finished.connect(self.paraxial_drag_finished.emit)
        self.diameter.drag_finished.connect(self.paraxial_drag_finished.emit)

        # The aberrations (#323) are in a panel beside the side view: this shows or hides it.
        self.aberrations_button = QToolButton()
        self.aberrations_button.setText("Aberrations")
        self.aberrations_button.setToolTip(ABERRATIONS_TOOLTIP)
        self.aberrations_button.setFixedHeight(BOX_HEIGHT_PX)
        self.aberrations_button.setCheckable(True)
        layout.addWidget(self.aberrations_button)
        # Last in the row, so that it moves nothing when it comes and goes
        self.sine_words = QLabel("Ideal objective: f \u00d7 sin(angle)")
        self.sine_words.setObjectName("hintLabel")
        self.sine_words.setToolTip("Where light lands: as behind a real objective")
        self.sine_words.setVisible(False)
        layout.addWidget(self.sine_words)
        return layout

    def _change_focal_length_sign(self) -> None:
        self.focal_length.set_value(-self.focal_length.value())
        self._emit_paraxial_changed()

    def _emit_paraxial_changed(self) -> None:
        self.paraxial_changed.emit(*self.paraxial_values_mm())

    def _build_aperture_page(self) -> QHBoxLayout:
        """The shape and size of the selected aperture (see ``ApertureSettings``)."""
        layout = self._new_page()
        self.aperture_settings = ApertureSettings()
        self.aperture_slider = self.aperture_settings.slider
        layout.addWidget(self.aperture_settings)
        self.aperture_settings.diameter_changed.connect(self.aperture_changed.emit)
        self.aperture_settings.rectangle_changed.connect(self.aperture_rectangle_changed.emit)
        self.aperture_slider.drag_finished.connect(self.aperture_drag_finished.emit)
        return layout

    def show_aperture_page(self) -> None:
        """Show the settings of the selected aperture."""
        self.pages.setCurrentWidget(self.aperture_page.parentWidget())

    def _build_detector_page(self) -> QHBoxLayout:
        """The selected detector's shape and size (see ``DetectorSettings``)."""
        layout = self._new_page()
        self.detector_settings = DetectorSettings()
        layout.addWidget(self.detector_settings)
        return layout

    def _build_image_page(self) -> QHBoxLayout:
        """The radii of the selected image surface (see ``ImageRadiusControl``)."""
        layout = self._new_page()
        self.image_radius = ImageRadiusControl()  # connected by the main window
        layout.addWidget(self.image_radius)
        return layout

    def show_image_page(self) -> None:
        """Show the settings of the selected image plane."""
        self.pages.setCurrentWidget(self.image_page.parentWidget())

    def is_showing_image_page(self) -> bool:
        """True while the bar holds the image plane's settings."""
        return self.pages.currentWidget() is self.image_page.parentWidget()

    def _build_mirror_page(self) -> QHBoxLayout:
        """The selected fold mirror's, or the next one's, settings (see ``MirrorSettings``)."""
        layout = self._new_page()
        self.mirror_settings = MirrorSettings()
        layout.addWidget(self.mirror_settings)
        return layout

    def show_lens_turn_page(self) -> None:
        """Show how far the selected cylindrical or rectangular lens is turned (#365)."""
        self.pages.setCurrentWidget(self.lens_turn_page.parentWidget())

    def show_plate_tilt_page(self) -> None:
        """Show how far the selected flat plate (not a window) is tilted (#425)."""
        self.pages.setCurrentWidget(self.plate_tilt_page.parentWidget())

    def show_lens_coating_page(self) -> None:
        """Show the coating of the selected lens, where it can be set (#316)."""
        self.pages.setCurrentWidget(self.lens_coating_page.parentWidget())

    def show_collar_page(self) -> None:
        """Show the correction collar of the selected objective."""
        self.pages.setCurrentWidget(self.collar_page.parentWidget())

    def show_instrument_page(self) -> None:
        """Show the inputs of the selected instrument (#377)."""
        self.pages.setCurrentWidget(self.instrument_page.parentWidget())

    def show_detector_page(self) -> None:
        """Show the settings of the selected detector."""
        self.pages.setCurrentWidget(self.detector_page.parentWidget())

    def is_dragging(self) -> bool:
        """True while the mouse holds the aperture slider, one of the paraxial lens's or one
        of the fields'."""
        sliders = (self.aperture_slider, self.focal_length, self.diameter)
        fields = self.field_settings is not None and self.field_settings.is_dragging()
        return fields or any(slider.is_dragging() for slider in sliders)

    def end_drag(self) -> None:
        """Let go of the slider held, as a release of the mouse does."""
        for slider in (self.aperture_slider, self.focal_length, self.diameter):
            slider.end_drag()
        if self.field_settings is not None:
            self.field_settings.end_drag()

    def add_field_page(self, settings: FieldSettings) -> None:
        """Use the fields' controls (made by the window, which has the model) while nothing
        is selected, and with "Add field"."""
        self.field_settings = settings
        page = self._new_page().parentWidget()
        assert page is not None
        page.layout().addWidget(settings)
        settings.installEventFilter(self.dragger)  # its empty space moves the window too
        self.page_of_tool[Tool.MOVE] = self.page_of_tool[Tool.ADD_FIELD] = page

    def show_empty_page(self) -> None:
        """Show no settings: for a tool, or a selected thing, that has none."""
        self.pages.setCurrentWidget(self.empty_page.parentWidget())

    def show_page(self, tool: Tool) -> None:
        """Show the settings of a tool (an empty bar for a tool without any)."""
        self.pages.setCurrentWidget(self.page_of_tool.get(tool, self.empty_page.parentWidget()))

    def _fit_to_current_page(self) -> None:
        """Make the stack of pages as wide as the page showing, not as its widest page.

        A stack counts no page whose size policy is "ignored", so only the current one is
        given another; then the controls further along the bar (the named designs) have room.
        """
        for row in range(self.pages.count()):
            page = self.pages.widget(row)
            assert page is not None
            shown = page is self.pages.currentWidget()
            policy = QSizePolicy.Policy.Preferred if shown else QSizePolicy.Policy.Ignored
            page.setSizePolicy(policy, policy)
        self.pages.updateGeometry()

    # ------------------------------------------------------------------ values

    def paraxial_values_mm(self) -> tuple[float, float]:
        """The paraxial focal length and diameter shown, in mm (a focal length of 0 is no lens)."""
        return self.focal_length.value(), self.diameter.value()

    def set_paraxial_values_mm(
        self, focal_length_mm: float, diameter_mm: float, sine_condition: bool = False
    ) -> None:
        """Show a focal length and diameter, without emitting ``paraxial_changed``.
        ``sine_condition``: it is an ideal objective, whose focal length is positive."""
        self.sine_words.setVisible(sine_condition)
        self.sign_button.setEnabled(not sine_condition)
        self.focal_length.set_value(focal_length_mm)
        self.diameter.set_value(diameter_mm)

    def add_design_bar(self, widget: QWidget) -> None:
        """Put the named designs' bar (a ``CollapsibleWidget``) at the right-hand end."""
        self.collapsible = widget  # type: ignore[assignment]
        self.collapsible_action = self.addWidget(widget)

    # ------------------------------------------------------------------ fitting

    def resizeEvent(self, event: QResizeEvent) -> None:
        """Fit the bar's contents to its new width."""
        self.fit_to_width()
        super().resizeEvent(event)

    def event(self, event: QEvent) -> bool:
        """Fit again when a control changes size, e.g. another tool's page is shown."""
        if event.type() == QEvent.Type.LayoutRequest:
            self.fit_to_width()
        return super().event(event)

    def fit_to_width(self) -> None:
        """Collapse the named designs when short of room, so that the tool's settings stay in
        the bar."""
        if self.collapsible is None:
            return
        self._fit_beam_fill()
        rest = self._width_of_the_rest()
        available = self.width() - rest
        compact = self.collapsible.width_when(False) > available
        self.collapsible.set_compact(compact)

        # A widget in the overflow menu is hidden, so its change of size goes unnoticed by
        # the toolbar's layout: tell it, but only on a change, as telling it brings us back.
        fitted = (self.width(), rest, compact)
        layout = self.layout()
        if fitted != self._fitted and layout is not None:
            self._fitted = fitted
            layout.invalidate()
            layout.activate()  # now, not at the next event: the bar may be painted before that

    def _fit_beam_fill(self) -> None:
        """Hide how the beam fills a scanning mirror where the bar has no room for it beside the
        mirror's settings and the named designs."""
        assert self.collapsible is not None
        controls = self.mirror_settings.beam_fill
        if (
            controls.fill is None
            or self.pages.currentWidget() is not self.mirror_page.parentWidget()
        ):
            return
        layout = self.mirror_settings.layout()
        assert layout is not None
        group_px = controls.minimumWidth() + layout.spacing()
        others_px = self._width_of_the_rest() - (0 if controls.isHidden() else group_px)
        has_room = others_px + group_px + self.collapsible.width_when(True) <= self.width()
        if has_room != controls.has_room:
            controls.set_has_room(has_room)
            layout.activate()

    def _width_of_the_rest(self) -> int:
        """The width of everything but the named designs (px),
        including the spacing between all the bar's items."""
        layout = self.layout()
        assert layout is not None
        margins = layout.contentsMargins()
        total = margins.left() + margins.right()
        actions = self.actions()
        total += layout.spacing() * max(len(actions) - 1, 0)
        for action in actions:
            if action is self.collapsible_action:
                continue
            widget = self.widgetForAction(action)
            if widget is None or not action.isVisible():
                continue
            if widget is self.pages:  # as wide as the page showing
                if widget.isHidden():  # behind >>
                    _forget_old_size_hints(widget)
                widget = self.pages.currentWidget()
                assert widget is not None
            widget.ensurePolished()
            width = max(widget.sizeHint().width(), widget.minimumWidth())
            total += min(width, widget.maximumWidth())
        return total
