"""What must hold on a small screen and in any font: no number loses its first digits, the window
fits a laptop of 1366 x 768 at 150 % (911 x 512 of Qt's pixels), and dialogs scroll above buttons
that stay in reach."""

import re

import pytest
from PyQt6.QtCore import QPoint, QPointF, QSize, Qt
from PyQt6.QtGui import QWheelEvent
from PyQt6.QtWidgets import QApplication, QDialogButtonBox, QLabel, QStyleOptionComboBox, QWidget

from raycrafter.core import newtonian
from raycrafter.core.instrument_kinds import InstrumentKind
from raycrafter.core.instruments import KINDS
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.elided_label import ElidedLabel
from raycrafter.gui.instrument_actions import InstrumentDialog
from raycrafter.gui.instrument_chooser import InstrumentChooser
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.published_instrument_dialog import PublishedInstrumentDialog
from raycrafter.gui.search_window import SMALLEST_SIZE
from raycrafter.gui.style import TOOL_ICON_SIZE_PX
from raycrafter.gui.telescope_dialogs import HUBBLE, REFRACTOR, SCT, TelescopeDialog
from raycrafter.gui.tolerance_actions import ToleranceDialog
from tests.act508 import act508_model

SMALL_SCREEN = QSize(911, 482)  # less a title bar


def test_a_label_too_narrow_for_its_number_keeps_the_start(application):
    label = ElidedLabel()
    label.setAlignment(Qt.AlignmentFlag.AlignRight)
    label.set_full_text("Ø 2.5 mm, 48 % of light")
    whole = label.full_width()
    for width in range(1, whole + 40, 3):
        label.resize(width, 20)
        shown = label.text()
        if shown != label.full_text:
            assert shown == "" or shown.endswith("…")
            kept = shown.removesuffix("…").rstrip()
            assert label.full_text.startswith(kept)
            assert not re.search(r"(2|2\.|4)$", kept)  # never part of a number
            assert width < whole and label.toolTip() == label.full_text
    assert label.text() == label.full_text


def test_the_readout_beside_a_plots_name_is_whole_or_left_out(application):
    """The card's "Ø 2.5 mm" read "5 mm": the drop-down beside it had pushed its start away."""
    window = MainWindow(act508_model())
    window.show()
    heading = window.left_tabs.heading
    window.set_analysis_mode(next(mode for mode in window.mode_actions if mode.name == "FIELD"))
    window.left_tabs.setCurrentWidget(window.alignment_card_panel)
    window.finish_pending_redraw()
    for width in (1900, 1600, 1400, 1250, 1150, 1000, 100):
        window.resize(width, 700)
        application.processEvents()
        value = heading.value
        assert value.full_text
        if value.text() == value.full_text:
            seen_whole = True
            metrics = value.fontMetrics()
            assert metrics.horizontalAdvance(value.text()) <= value.contentsRect().width()
        else:
            assert value.text() == "" and value.toolTip() == value.full_text
    assert seen_whole
    window.close()


def test_a_drop_down_too_narrow_for_its_choice_keeps_the_start(application):
    """The cube's "polarising" read "olarising"."""
    box = CurrentFirstComboBox()
    box.set_text_alignment(Qt.AlignmentFlag.AlignRight)
    box.addItem("polarising")
    option = QStyleOptionComboBox()
    for width in (40, 60, 80, 300):
        box.resize(width, 24)
        box.initStyleOption(option)
        shown = box.shown_text(option)
        assert shown == "polarising" or shown.endswith("…") or shown == ""
        assert "polarising".startswith(shown.removesuffix("…"))
    assert shown == "polarising"


def test_the_cubes_kinds_and_the_telescopes_names_have_room(application):
    window = MainWindow()
    window.show()
    bar = window.context_bar
    for box in bar.findChildren(CurrentFirstComboBox):
        texts = [box.itemText(row) for row in range(box.count())]
        if "polarising" in texts:
            option = QStyleOptionComboBox()
            box.ensurePolished()
            for row in range(box.count()):
                box.initStyleOption(option)
                option.currentText = box.itemText(row)
                assert box.shown_text(option) == box.itemText(row)
            break
    else:
        pytest.fail("no box with the cube's kinds")
    window.close()


def test_the_main_window_fits_a_small_laptop_with_every_tool_and_axis(application):
    window = MainWindow(act508_model())
    window.show()
    window.resize(100, 100)
    application.processEvents()
    assert window.height() <= SMALL_SCREEN.height()
    # Its width is held by the source's editor, whose form is as wide as its font makes it.
    others_px = window.width() - window.editor_scroll.minimumWidth()
    assert others_px <= SMALL_SCREEN.width() - 420
    palette = window.tool_palette
    assert palette.sizeHint().height() <= palette.height()  # no tool in an overflow menu
    for pane in (window.left_tabs, window.middle_tabs, window.right_tabs):
        plot = pane.currentWidget()
        assert plot.height() <= pane.height()  # else its lower axis is out of sight
    window.resize(1400, 900)
    application.processEvents()
    assert palette.iconSize().height() == TOOL_ICON_SIZE_PX
    window.close()


def published() -> InstrumentKind:
    return KINDS["twinkle"]


@pytest.mark.parametrize(
    "make",
    [
        lambda: InstrumentDialog(None, newtonian.KIND),
        lambda: InstrumentDialog(None, KINDS["relay_4f"]),
        lambda: TelescopeDialog(None, REFRACTOR),
        lambda: TelescopeDialog(None, SCT),
        lambda: TelescopeDialog(None, HUBBLE),
        lambda: ToleranceDialog(None, act508_model()),
        lambda: PublishedInstrumentDialog(None, published()),
        lambda: InstrumentChooser(None, KINDS["remote_focusing"]),
    ],
)
def test_a_dialog_fits_a_small_screen_with_its_buttons_in_reach(application, make):
    dialog = make()
    # With room for it, nothing scrolls and no text is cut
    wanted = dialog.size_within(QSize(5000, 5000))
    dialog.resize(wanted)
    dialog.show()
    application.processEvents()
    assert dialog.scroller.verticalScrollBar().maximum() == 0
    assert dialog.scroller.horizontalScrollBar().maximum() == 0
    content = dialog.scroller.widget()
    for label in content.findChildren(QLabel):
        if label.wordWrap() and label.isVisible() and label.minimumHeight() == 0:
            assert label.height() >= label.heightForWidth(label.width())
    # Without, it is no larger than the screen and its buttons are inside it
    fitted = dialog.size_within(SMALL_SCREEN)
    assert fitted.width() <= SMALL_SCREEN.width() and fitted.height() <= SMALL_SCREEN.height()
    dialog.resize(fitted)
    application.processEvents()
    assert dialog.size() == fitted
    buttons = dialog.findChild(QDialogButtonBox)
    place = buttons.mapTo(dialog, QPoint(0, 0))
    assert dialog.rect().contains(place) and dialog.rect().contains(
        place + QPoint(buttons.width() - 1, buttons.height() - 1)
    )
    assert buttons.height() >= buttons.sizeHint().height()
    dialog.close()


def send_wheel(widget: QWidget) -> None:
    middle = QPointF(widget.rect().center())
    QApplication.sendEvent(
        widget,
        QWheelEvent(
            middle,
            widget.mapToGlobal(middle),
            QPoint(0, 0),
            QPoint(0, -120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        ),
    )


def test_the_wheel_scrolls_a_dialog_and_changes_no_number_on_the_way(application):
    dialog = ToleranceDialog(None, act508_model())
    dialog.show()
    dialog.resize(dialog.width(), 250)
    application.processEvents()
    before, choice = dialog.decentre.value(), dialog.mount.currentIndex()
    for box in (dialog.decentre, dialog.mount):
        box.clearFocus()
        send_wheel(box)
    assert dialog.decentre.value() == before and dialog.mount.currentIndex() == choice
    assert dialog.scroller.verticalScrollBar().value() > 0
    dialog.close()


def test_the_optimisers_smallest_size_fits_a_small_screen():
    assert SMALLEST_SIZE.width() <= SMALL_SCREEN.width()
    assert SMALLEST_SIZE.height() <= SMALL_SCREEN.height()
