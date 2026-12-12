"""The "About RayCrafter" box: the app icon, name, version and a link to the project."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

import raycrafter
from raycrafter.gui.style import make_app_icon

PROJECT_URL = "https://github.com/raycrafter-optical-design/raycrafter"
DOCS_URL = "https://raycrafter-optical-design.github.io/raycrafter-docs/index.html"
EVALUATION_URL = "https://raycrafter-optical-design.github.io/evaluation/"
ICON_SIZE_PX = 96


def evaluation_url_with_link(port: int, browser_token: str) -> str:
    """The evaluation site's address with this window's link in the fragment (#292).

    The fragment is never sent to a server: only the page's own script reads it, to let its
    "Open in RayCrafter" buttons reach this window's listener.
    """
    return f"{EVALUATION_URL}#raycrafter={port}:{browser_token}"


class AboutDialog(QDialog):
    """A small box with the icon on the left and the name, version and link on the right."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("About RayCrafter")

        icon_label = QLabel()
        icon_label.setPixmap(make_app_icon().pixmap(ICON_SIZE_PX, ICON_SIZE_PX))
        icon_label.setAlignment(Qt.AlignmentFlag.AlignTop)

        # From git in a checkout, else the installed metadata (setuptools-scm); see raycrafter/_version.py.
        version = getattr(raycrafter, "__version__", "unknown")
        self.text_label = QLabel(
            "<h2>RayCrafter</h2>"
            f"<p>Version {version}</p>"
            "<p>Lens-level optical design: place off-the-shelf lenses on an optical axis<br>"
            "and see spots, MTF and aberrations update live.</p>"
            f'<p><a href="{PROJECT_URL}">{PROJECT_URL}</a></p>'
        )
        self.text_label.setTextFormat(Qt.TextFormat.RichText)
        self.text_label.setOpenExternalLinks(True)  # the link opens in the web browser

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)  # Close has the "reject" role

        content_row = QHBoxLayout()
        content_row.setSpacing(18)
        content_row.addWidget(icon_label)
        content_row.addWidget(self.text_label)
        layout = QVBoxLayout(self)
        layout.addLayout(content_row)
        layout.addWidget(buttons)
