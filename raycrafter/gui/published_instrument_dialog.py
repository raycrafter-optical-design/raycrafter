"""The window shown before an instrument taken from a paper is put on the bench: what it is, the
paper with a link to it, its licence if the paper gives one, and the page that compares it with
Zemax.

Instruments > (a published kind) opens it in place of a window that asks for the inputs. All it says
comes from the kind (``InstrumentKind.publication``). OK puts the instrument on the bench
(``gui.instrument_actions``); Cancel changes nothing.
"""

from __future__ import annotations

from html import escape

from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFrame,
    QLabel,
    QLayout,
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.core.instrument_kinds import InstrumentKind
from raycrafter.gui.style import section_label

TEXT_WIDTH_PX = 430
TITLE_SIZE_PX = 24


def link_text(url: str, text: str) -> str:
    """A link in rich text, in the program's blue."""
    return f'<a href="{escape(url)}" style="color: {palette.ACCENT_DARK};">{escape(text)}</a>'


class PublishedInstrumentDialog(QDialog):
    """Introduces a published instrument, with OK and Cancel.

    Parameters
    ----------
    parent : QWidget or None
        The window it belongs to.
    kind : InstrumentKind
        A kind with a ``publication``.
    """

    def __init__(self, parent: QWidget | None, kind: InstrumentKind) -> None:
        super().__init__(parent)
        publication = kind.publication
        if publication is None:
            raise ValueError(f"The {kind.title} does not come from a paper")
        self.kind = kind
        self.setWindowTitle(kind.title)
        self.rows = QVBoxLayout(self)
        self.rows.setContentsMargins(26, 20, 26, 18)
        self.rows.setSpacing(10)
        self.rows.addWidget(section_label(kind.title, TITLE_SIZE_PX))
        for paragraph in publication.introduction:
            self._add_text(escape(paragraph))
        self._add_rule()

        self.rows.addWidget(section_label("Paper"))
        paper = (publication.paper_title, publication.authors, publication.journal)
        title, authors, journal = map(escape, paper)
        shown_address = publication.url.removeprefix("https://")
        self.paper_label = self._add_text(
            f"<i>{title}</i><br>{authors}<br>{journal}<br>{link_text(publication.url, shown_address)}"
        )
        self.licence_label: QLabel | None = None
        if publication.licence:
            self.rows.addSpacing(2)
            self.rows.addWidget(section_label("Licence"))
            self.licence_label = self._add_text(
                link_text(publication.licence_url, publication.licence)
                if publication.licence_url
                else escape(publication.licence)
            )
        self.validation_label: QLabel | None = None
        if publication.validation:
            self.rows.addSpacing(2)
            self.rows.addWidget(section_label("Checked against Zemax"))
            self.validation_label = self._add_text(
                f"{escape(publication.validation_text)} "
                f"{link_text(publication.validation_url, 'See the comparison')}"
            )
        self.rows.addSpacing(6)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.rows.addWidget(self.buttons)
        # As high as its text needs in the font in use, whatever the system.
        self.rows.setSizeConstraint(QLayout.SizeConstraint.SetFixedSize)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setFocus()  # not the first link

    def _add_text(self, rich_text: str) -> QLabel:
        """Add a paragraph whose links open in the web browser."""
        label = QLabel(rich_text)
        label.setTextFormat(Qt.TextFormat.RichText)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        label.setWordWrap(True)
        label.setFixedWidth(TEXT_WIDTH_PX)
        label.linkActivated.connect(lambda url: QDesktopServices.openUrl(QUrl(url)))
        self.rows.addWidget(label)
        return label

    def _add_rule(self) -> None:
        """Add a fine line between what the instrument is and where it comes from."""
        rule = QFrame()
        rule.setFixedHeight(1)
        rule.setStyleSheet(f"background: {palette.BORDER}; border: none;")
        self.rows.addSpacing(2)
        self.rows.addWidget(rule)
