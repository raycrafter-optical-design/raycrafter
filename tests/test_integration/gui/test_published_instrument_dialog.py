"""GUI tests: the window that introduces an instrument taken from a paper."""

from dataclasses import replace

import pytest
from PyQt6.QtGui import QTextDocument
from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QLabel

from raycrafter.core import newtonian
from raycrafter.core.instruments import KINDS
from raycrafter.core.parabolic_scan_engine import KIND as SCAN_ENGINE
from raycrafter.gui import published_instrument_dialog
from raycrafter.gui.published_instrument_dialog import PublishedInstrumentDialog

PUBLISHED = [kind for kind in KINDS.values() if kind.publication is not None]


def shown(application, kind) -> PublishedInstrumentDialog:
    """The window, open but not waiting for an answer."""
    dialog = PublishedInstrumentDialog(None, kind)
    dialog.show()
    application.processEvents()
    return dialog


def plain_text(label: QLabel) -> str:
    """A label's words without its mark-up."""
    document = QTextDocument()
    document.setHtml(label.text())
    return document.toPlainText()


@pytest.mark.parametrize("kind", PUBLISHED, ids=lambda kind: kind.name)
def test_it_says_what_the_instrument_is_and_names_the_paper(application, kind):
    dialog = shown(application, kind)
    text = "\n".join(plain_text(label) for label in dialog.findChildren(QLabel))
    publication = kind.publication
    for expected in (kind.title, *publication.introduction, publication.paper_title):
        assert expected in text.replace("\u00a0", " ")
    assert publication.url in dialog.paper_label.text()
    assert (dialog.licence_label is None) == (publication.licence == "")
    # Every one has been compared with Zemax, and says where to see it
    assert dialog.validation_label is not None
    assert f'href="{publication.validation_url}"' in dialog.validation_label.text()
    dialog.close()


@pytest.mark.parametrize("stretch_percent", [100, 125])
@pytest.mark.parametrize("kind", PUBLISHED, ids=lambda kind: kind.name)
def test_wide_fonts_cut_nothing_off(application, kind, stretch_percent):
    """Linux draws text wider than macOS."""
    usual, wide = application.font(), application.font()
    wide.setStretch(stretch_percent)
    application.setFont(wide)
    try:
        dialog = shown(application, kind)
        for label in dialog.findChildren(QLabel):
            needed = (
                label.heightForWidth(label.width())
                if label.wordWrap()
                else label.sizeHint().height()
            )
            assert label.height() >= needed, label.text()
            assert label.wordWrap() or label.width() >= label.sizeHint().width(), label.text()
        assert dialog.height() < 700  # a small laptop's screen
        dialog.close()
    finally:
        application.setFont(usual)


def test_the_links_open_in_the_browser(application, monkeypatch):
    opened = []
    monkeypatch.setattr(
        published_instrument_dialog.QDesktopServices,
        "openUrl",
        lambda url: opened.append(url.toString()),
    )
    licensed = replace(
        SCAN_ENGINE,
        publication=replace(
            SCAN_ENGINE.publication, licence="A licence", licence_url="https://example.org/licence"
        ),
    )
    dialog = shown(application, licensed)
    dialog.paper_label.linkActivated.emit(SCAN_ENGINE.publication.url)
    dialog.licence_label.linkActivated.emit("https://example.org/licence")
    assert opened == ["https://doi.org/10.1117/12.903430", "https://example.org/licence"]
    assert plain_text(dialog.licence_label) == "A licence"
    dialog.close()


@pytest.mark.parametrize(
    "button, answer",
    [
        (QDialogButtonBox.StandardButton.Ok, QDialog.DialogCode.Accepted),
        (QDialogButtonBox.StandardButton.Cancel, QDialog.DialogCode.Rejected),
    ],
)
def test_ok_and_cancel(application, button, answer):
    dialog = shown(application, SCAN_ENGINE)
    dialog.buttons.button(button).click()
    assert dialog.result() == answer


def test_an_instrument_from_no_paper_has_no_such_window(application):
    with pytest.raises(ValueError, match="does not come from a paper"):
        PublishedInstrumentDialog(None, newtonian.KIND)
