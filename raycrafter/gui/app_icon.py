"""The RayCrafter app icon: the logo on a rounded tile.

Kept apart from ``raycrafter.gui.style`` because ``raycrafter.gui.app`` sets the icon straight
after creating the QApplication, before the slow imports (pyqtgraph, Optiland). Otherwise the
macOS Dock shows Python's plain icon until they finish. So this module imports only Qt and the
palette, as ``raycrafter.gui.splash`` does.
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QRectF
from PyQt6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

from raycrafter import palette

APP_LOGO = Path(__file__).parent / "assets" / "app_icon.png"


def make_app_icon() -> QIcon:
    """The RayCrafter logo on a rounded tile.

    Set on the QApplication, this replaces the generic Python icon in the macOS Dock and
    the window icon elsewhere.
    """
    size = 512
    pixmap = QPixmap(size, size)
    pixmap.fill(QColor(0, 0, 0, 0))
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

    # Rounded tile, with the usual margin macOS icons leave round the edge. The logo is a
    # square picture with no transparency, so it is cut to the tile's shape.
    margin = size * 0.06
    tile = QRectF(margin, margin, size - 2 * margin, size - 2 * margin)
    outline = QPainterPath()
    outline.addRoundedRect(tile, size * 0.2, size * 0.2)
    logo = QPixmap(str(APP_LOGO))
    painter.setClipPath(outline)
    painter.drawPixmap(tile, logo, QRectF(logo.rect()))
    painter.setClipping(False)
    painter.setPen(QPen(QColor(palette.BORDER), 4))
    painter.drawPath(outline)
    painter.end()
    return QIcon(pixmap)
