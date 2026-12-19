"""The start-up splash screen: the RayCrafter picture, with what is loading and the version below.

Started from a desktop icon on Windows there is no terminal, so the several seconds that Qt,
Optiland and the window take to load would otherwise show nothing. ``StartupProgress`` prints
each step, as the command line always has, and also shows it on the splash.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QFontDatabase, QPainter, QPixmap
from PyQt6.QtWidgets import QApplication, QSplashScreen

from raycrafter import palette
from raycrafter.updates import short_version

PICTURE = Path(__file__).parent / "assets" / "splash_art.png"
SPLASH_WIDTH_PX = 720  # logical pixels; the picture is twice this wide, for sharp high-DPI screens
STATUS_BAND_HEIGHT_PX = 24
STATUS_MARGIN_PX = 12
STATUS_FONT_PX = 14


def _serif_family() -> str:
    """The first installed serif face of the window's look, else Qt's name for any serif.

    Not ``gui.style.serif_family``: that module imports pyqtgraph and numpy, which is slow and
    is what the splash is there to cover.
    """
    installed = set(QFontDatabase.families())
    wanted = ("EB Garamond", "Baskerville", "Palatino Linotype", "Palatino", "Georgia")
    return next((family for family in wanted if family in installed), "serif")


def _status_font() -> QFont:
    """The small serif lettering of the strip under the picture."""
    font = QFont(_serif_family())
    font.setPixelSize(STATUS_FONT_PX)
    return font


def _status_rect(width: float, height: float) -> QRectF:
    """Where the strip's text goes, in a splash of this size (logical pixels)."""
    band = QRectF(0, height - STATUS_BAND_HEIGHT_PX, width, STATUS_BAND_HEIGHT_PX)
    return band.adjusted(STATUS_MARGIN_PX, 0, -STATUS_MARGIN_PX, 0)


def _version_text(version: str) -> str:
    """The version as written at the right of the strip."""
    return f"version {short_version(version)}"


def draw_splash(version: str, device_pixel_ratio: float = 1.0) -> QPixmap:
    """The splash's picture, left clear, above a narrow strip in the colour of its bottom edge.

    The strip carries the ``version`` at its right; ``QSplashScreen.showMessage`` writes the
    progress at its left.
    """
    width = round(SPLASH_WIDTH_PX * device_pixel_ratio)
    art = QPixmap(str(PICTURE))
    if not art.isNull():
        art = art.scaledToWidth(width, Qt.TransformationMode.SmoothTransformation)
    art_height = art.height() if not art.isNull() else round(width * 9 / 16)
    picture_height = art_height / device_pixel_ratio
    height = art_height + round(STATUS_BAND_HEIGHT_PX * device_pixel_ratio)

    pixmap = QPixmap(width, height)
    pixmap.fill(QColor(palette.WINDOW))
    pixmap.setDevicePixelRatio(device_pixel_ratio)
    logical_height = height / device_pixel_ratio

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    band = QRectF(0, picture_height, SPLASH_WIDTH_PX, logical_height - picture_height)
    if not art.isNull():
        painter.drawPixmap(QRectF(0, 0, SPLASH_WIDTH_PX, picture_height), art, QRectF(art.rect()))
        # The paper is shaded unevenly, so the strip takes the picture's own bottom rows,
        # smoothed to a few colours across, not one colour from the palette.
        edge = art.copy(0, art.height() - 8, art.width(), 8).scaled(
            12,
            1,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        painter.drawPixmap(band, edge, QRectF(0.5, 0, 11, 1))

    divider = QColor(palette.BORDER)
    divider.setAlpha(150)
    painter.fillRect(QRectF(0, picture_height, SPLASH_WIDTH_PX, 0.5), divider)

    painter.setPen(QColor(palette.TEXT_SECONDARY))
    painter.setFont(_status_font())
    flags = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight
    painter.drawText(
        _status_rect(SPLASH_WIDTH_PX, logical_height), int(flags), _version_text(version)
    )
    painter.end()
    return pixmap


def activate_application() -> None:
    """Bring this program in front of the others, on macOS.

    A program started from a terminal is not the frontmost application, so its first window
    opens behind the terminal's. Qt's ``raise_`` and ``activateWindow`` do not change that; the
    system's own "activate this application" does. It is called through the Objective-C runtime,
    which is always there, so that no extra package is needed. Does nothing elsewhere or if the
    call is not possible: the splash is then merely behind other windows.
    """
    if sys.platform != "darwin":
        return
    try:
        import ctypes

        objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.dylib")
        ctypes.cdll.LoadLibrary("/System/Library/Frameworks/AppKit.framework/AppKit")
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.objc_msgSend.restype = ctypes.c_void_p
        objc.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        application = objc.objc_msgSend(
            objc.objc_getClass(b"NSApplication"), objc.sel_registerName(b"sharedApplication")
        )
        objc.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool]
        objc.objc_msgSend(application, objc.sel_registerName(b"activateIgnoringOtherApps:"), True)
    except (OSError, AttributeError, ctypes.ArgumentError):
        pass


class _Splash(QSplashScreen):
    """A splash that writes its message at the left of the strip under the picture."""

    def __init__(self, pixmap: QPixmap, version: str) -> None:
        super().__init__(pixmap, Qt.WindowType.WindowStaysOnTopHint)
        self.version = version

    def drawContents(self, painter: QPainter) -> None:  # noqa: N802  (Qt's name)
        painter.setPen(QColor(palette.TEXT_SECONDARY))
        painter.setFont(_status_font())
        rect = _status_rect(self.width(), self.height())
        metrics = painter.fontMetrics()
        # a long message is cut short rather than running into the version
        room = rect.width() - metrics.horizontalAdvance(_version_text(self.version))
        message = metrics.elidedText(
            self.message(), Qt.TextElideMode.ElideRight, int(room) - STATUS_MARGIN_PX
        )
        flags = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft
        painter.drawText(rect, int(flags), message)


class StartupProgress:
    """Say what start-up is doing: print it, and show it on the splash once there is one.

    The command line prints each step, so ``message`` always prints. ``show`` puts the splash on
    screen (it needs a ``QApplication``); until then, and after ``finish``, messages only print.
    """

    def __init__(self, version: str) -> None:
        self.version = version
        self.splash: _Splash | None = None

    def show(self) -> None:
        """Open the splash screen, which stays on top of other windows until ``finish``."""
        ratio = QApplication.primaryScreen().devicePixelRatio()
        self.splash = _Splash(draw_splash(self.version, ratio), self.version)
        self.splash.show()
        self.splash.raise_()
        self.splash.activateWindow()
        activate_application()
        QApplication.processEvents()

    def message(self, text: str) -> None:
        """Print ``text`` and, when the splash is open, write it under the picture."""
        print(text, flush=True)
        if self.splash is not None:
            self.splash.showMessage(text)
            QApplication.processEvents()

    def finish(self, window) -> None:
        """Close the splash as ``window`` appears."""
        if self.splash is not None:
            self.splash.finish(window)
            self.splash = None
