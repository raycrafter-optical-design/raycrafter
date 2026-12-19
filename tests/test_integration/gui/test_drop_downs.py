"""GUI tests: every drop-down keeps its entries in one order."""

from PyQt6.QtWidgets import QComboBox

from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.main_window import MainWindow


def entries(box: QComboBox) -> list[str]:
    return [box.itemText(row) for row in range(box.count())]


def choose(box: CurrentFirstComboBox, text: str) -> None:
    box.setCurrentIndex(box.findText(text))


def open_and_close(box: CurrentFirstComboBox) -> list[str]:
    box.showPopup()
    shown = entries(box)
    box.hidePopup()
    return shown


def test_the_order_does_not_depend_on_the_choice(application):
    box = CurrentFirstComboBox()
    for letter in "ABCD":
        box.addItem(letter, letter.lower())
    changes = []
    box.currentIndexChanged.connect(changes.append)

    for letter in "CBA":
        choose(box, letter)
        assert open_and_close(box) == list("ABCD")
        assert box.currentText() == letter and box.currentData() == letter.lower()
    assert len(changes) == 3  # one per choice: opening the list is not a change


def test_every_drop_down_in_the_window_is_one_of_ours(application):
    window = MainWindow()
    boxes = window.findChildren(QComboBox)
    assert len(boxes) >= 5
    for box in boxes:
        assert isinstance(box, CurrentFirstComboBox), box.toolTip()
        if box.count() < 2:
            continue
        box.setCurrentIndex(box.count() - 1)
        before, chosen = entries(box), box.currentIndex()
        assert open_and_close(box) == before and box.currentIndex() == chosen, before
    window.close()


def test_the_beams_in_the_title_stay_with_their_entry(application):
    window = MainWindow()
    browser = window.lens_browser
    coatings = browser.filter_controls.coating_combo
    choose(coatings, "Uncoated")
    open_and_close(coatings)
    browser.set_design_wavelengths([800.0])
    assert coatings.currentText() == "Uncoated"
    assert sum(text.startswith("Suits the beams (800 nm)") for text in entries(coatings)) == 1
    window.close()
