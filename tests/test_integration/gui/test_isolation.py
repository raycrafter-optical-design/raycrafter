"""GUI tests: one test leaves nothing behind for the next (#251).

The two tests run in this order, within one module. The first leaves Shift held, as other
tests do by sending a key with a modifier. The second fails without the conftest's
``release_held_modifiers``.
"""

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QLineEdit, QTreeWidget, QTreeWidgetItem


def test_a_key_sent_with_a_modifier_leaves_it_held(application):
    box = QLineEdit()
    box.show()
    QTest.keyClick(box, Qt.Key.Key_Z, Qt.KeyboardModifier.ShiftModifier)
    assert QGuiApplication.keyboardModifiers() == Qt.KeyboardModifier.ShiftModifier


def test_the_next_test_starts_with_no_modifier_held(application):
    assert QGuiApplication.keyboardModifiers() == Qt.KeyboardModifier.NoModifier
    tree = QTreeWidget()
    tree.setSelectionMode(QTreeWidget.SelectionMode.ExtendedSelection)
    rows = [QTreeWidgetItem(tree, [str(number)]) for number in range(3)]
    tree.setCurrentItem(rows[0])
    tree.setCurrentItem(rows[2])
    assert tree.selectedItems() == [rows[2]]  # with Shift held, rows 0 to 2 would be
