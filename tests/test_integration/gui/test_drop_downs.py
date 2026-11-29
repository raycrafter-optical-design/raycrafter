"""GUI tests: every drop-down opens with its current choice at the top."""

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


def test_the_choice_is_on_top_and_the_rest_keep_their_order(application):
    box = CurrentFirstComboBox()
    for letter in "ABCD":
        box.addItem(letter, letter.lower())
    changes = []
    box.currentIndexChanged.connect(changes.append)

    assert open_and_close(box) == list("ABCD")
    choose(box, "C")
    assert open_and_close(box) == list("CABD")
    choose(box, "B")
    assert open_and_close(box) == list("BACD")  # not "BCAD": the usual order is kept
    choose(box, "A")
    assert open_and_close(box) == list("ABCD")
    assert box.currentData() == "a"
    assert len(changes) == 3  # one per choice: reordering is not a change

    box.addItem("E", "e")  # added later: it goes to the end
    choose(box, "D")
    assert open_and_close(box) == list("DABCE")


def test_every_drop_down_in_the_window_is_one_of_ours(application):
    window = MainWindow()
    boxes = window.findChildren(QComboBox)
    assert len(boxes) >= 5
    for box in boxes:
        assert isinstance(box, CurrentFirstComboBox), box.toolTip()
        if box.count() < 2:
            continue
        box.setCurrentIndex(box.count() - 1)
        chosen = box.currentData()
        box.showPopup()
        assert box.currentIndex() == 0 and box.currentData() == chosen, entries(box)
        box.hidePopup()
    window.close()


def test_the_beams_in_the_title_stay_with_their_entry_when_the_choice_moves(application):
    window = MainWindow()
    browser = window.lens_browser
    coatings = browser.filter_controls.coating_combo
    choose(coatings, "Uncoated")
    open_and_close(coatings)  # "Uncoated" is now the top row
    browser.set_design_wavelengths([800.0])
    assert coatings.currentText() == "Uncoated"
    assert sum(text.startswith("Suits the beams (800 nm)") for text in entries(coatings)) == 1
    window.close()
