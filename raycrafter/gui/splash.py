"""The start-up splash screen: a picture of the default bench, the version, and what is loading.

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

PICTURE = Path(__file__).parent / "assets" / "splash_bench.png"
SPLASH_WIDTH_PX = 720  # logical pixels; the picture is twice this wide, for sharp high-DPI screens
STATUS_BAND_HEIGHT_PX = 34
CARD_SIZE_PX = (440, 150)
TAGLINE = "Ray tracing for simple optical systems"


def _serif_family() -> str:
    """The first installed serif face of the window's look, else Qt's name for any serif.

    Not ``gui.style.serif_family``: that module imports pyqtgraph and numpy, which is slow and
    is what the splash is there to cover.
    """
    installed = set(QFontDatabase.families())
    wanted = ("EB Garamond", "Baskerville", "Palatino Linotype", "Palatino", "Georgia")
    return next((family for family in wanted if family in installed), "serif")


def draw_splash(version: str, device_pixel_ratio: float = 1.0) -> QPixmap:
    """The splash's picture: the default bench faded back, with a card naming RayCrafter and
    its ``version``, above a band that ``QSplashScreen.showMessage`` writes the progress on."""
    width = round(SPLASH_WIDTH_PX * device_pixel_ratio)
    bench = QPixmap(str(PICTURE))
    if not bench.isNull():
        bench = bench.scaledToWidth(width, Qt.TransformationMode.SmoothTransformation)
    height = bench.height() if not bench.isNull() else round(width * 0.62)
    pixmap = QPixmap(width, height)
    pixmap.fill(QColor(palette.WINDOW))
    pixmap.setDevicePixelRatio(device_pixel_ratio)
    logical_width, logical_height = SPLASH_WIDTH_PX, height / device_pixel_ratio

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    if not bench.isNull():
        painter.drawPixmap(QRectF(0, 0, logical_width, logical_height), bench, QRectF(bench.rect()))
    fade = QColor(palette.WINDOW)
    fade.setAlpha(150)
    painter.fillRect(QRectF(0, 0, logical_width, logical_height), fade)

    card_width, card_height = CARD_SIZE_PX
    card = QRectF(
        (logical_width - card_width) / 2,
        (logical_height - STATUS_BAND_HEIGHT_PX - card_height) / 2,
        card_width,
        card_height,
    )
    card_colour = QColor(palette.PAPER)
    card_colour.setAlpha(235)
    painter.setPen(QColor(palette.BORDER))
    painter.setBrush(card_colour)
    painter.drawRoundedRect(card, 14, 14)

    painter.setPen(QColor(palette.TEXT))
    painter.setFont(QFont(_serif_family(), 40))
    painter.drawText(
        QRectF(card.x(), card.y() + 14, card.width(), 62),
        Qt.AlignmentFlag.AlignCenter,
        "RayCrafter",
    )
    painter.setPen(QColor(palette.ACCENT_DARK))
    painter.setFont(QFont(_serif_family(), 16))
    painter.drawText(
        QRectF(card.x(), card.y() + 78, card.width(), 28),
        Qt.AlignmentFlag.AlignCenter,
        f"version {short_version(version)}",
    )
    painter.setPen(QColor(palette.TEXT_SECONDARY))
    painter.setFont(QFont(_serif_family(), 12))
    painter.drawText(
        QRectF(card.x(), card.y() + 110, card.width(), 24), Qt.AlignmentFlag.AlignCenter, TAGLINE
    )

    band = QRectF(0, logical_height - STATUS_BAND_HEIGHT_PX, logical_width, STATUS_BAND_HEIGHT_PX)
    painter.fillRect(band, QColor(palette.BAR))
    painter.setPen(QColor(palette.BORDER))
    painter.drawLine(band.topLeft(), band.topRight())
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
    """A splash that writes its message centred in the band at the bottom of the picture."""

    def drawContents(self, painter: QPainter) -> None:  # noqa: N802  (Qt's name)
        band = QRectF(
            0, self.height() - STATUS_BAND_HEIGHT_PX, self.width(), STATUS_BAND_HEIGHT_PX
        ).adjusted(12, 0, -12, 0)
        painter.setPen(QColor(palette.TEXT_SECONDARY))
        painter.setFont(self.font())
        flags = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft
        painter.drawText(band, int(flags), self.message())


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
        self.splash = _Splash(draw_splash(self.version, ratio), Qt.WindowType.WindowStaysOnTopHint)
        font = self.splash.font()
        font.setPointSize(10)
        self.splash.setFont(font)
        self.splash.show()
        self.splash.raise_()
        self.splash.activateWindow()
        activate_application()
        QApplication.processEvents()

    def message(self, text: str) -> None:
        """Print ``text`` and, when the splash is open, write it in the splash's bottom band."""
        print(text, flush=True)
        if self.splash is not None:
            self.splash.showMessage(text)
            QApplication.processEvents()

    def finish(self, window) -> None:
        """Close the splash as ``window`` appears."""
        if self.splash is not None:
            self.splash.finish(window)
            self.splash = None
