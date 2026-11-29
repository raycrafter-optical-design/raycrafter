"""The mount panel: adding mounts, changing them, and checking for clashes.

It takes the place of the bottom-right plots while the "Add mount" tool is active (clicking a
mount on the bench chooses that tool). At the top are the mounts that can be added, below them
those on the bench, and under those the values of the selected one. Every change is applied to
the model at once, and a refused one is explained in the status bar.

A mount can be one of the generic shapes, one the user has saved, or a real part read from
its STEP file, for which the panel also offers the file's direction along the axis.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from typing import TYPE_CHECKING

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from raycrafter.core import mounts
from raycrafter.core.model import OpticalModel
from raycrafter.core.mount_files import definition_file_path
from raycrafter.core.mount_state import FRAME_AXES, Bore, Mount, MountShape
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.tool_palette import Tool

if TYPE_CHECKING:
    from raycrafter.gui.main_window import MainWindow

STEP_FILTER = "STEP files (*.step *.stp)"
NOTHING = -1  # the "follows" choice for a mount that stands on its own
DEFAULT_FRONT_Z_MM = 20.0  # where a mount goes on a bench with no lens
SPACE_BEHIND_MM = 5.0  # between a new mount and the last one, once every lens has one
MAX_SIZE_MM = 10000.0
BORE_COLUMNS = ["Start", "Length", "Diameter"]  # in mm
LIST_HEIGHT_PX = 72  # room for about four mounts; more scroll


class MountPanel(QWidget):
    """The controls for the design's mounts.

    Parameters
    ----------
    model : OpticalModel
        The bench whose mounts are shown and changed.

    Signals
    -------
    mounts_changed(object)
        The mounts were changed. The argument is the undo merge key (None for a change that
        is a step of its own).
    selection_changed(object)
        The index of the mount now selected, or None.
    message(str)
        Something to tell the user, such as why a change was refused.
    """

    mounts_changed = pyqtSignal(object)
    selection_changed = pyqtSignal(object)
    message = pyqtSignal(str)

    def __init__(self, model: OpticalModel) -> None:
        super().__init__()
        self.model = model
        self.selected_index: int | None = None
        self._shown_bores: list[Bore] | None = None

        layout = QVBoxLayout(self)
        self._build_list_rows(layout)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.form = self._build_form()
        scroll.setWidget(self.form)
        layout.addWidget(scroll, stretch=1)
        self.refresh()

    def _build_list_rows(self, layout: QVBoxLayout) -> None:
        """The row for adding a mount, the list of those on the bench and the clash check."""
        self.available_box = CurrentFirstComboBox()
        self.add_button = QPushButton("Add")
        self.add_button.clicked.connect(self.add_chosen_mount)
        self.step_button = QPushButton("From STEP file...")
        self.step_button.setToolTip("Add a real part, such as one downloaded from its maker")
        self.step_button.clicked.connect(self.add_from_step)
        add_row = QHBoxLayout()
        add_row.addWidget(self.available_box, stretch=1)
        add_row.addWidget(self.add_button)
        add_row.addWidget(self.step_button)
        layout.addLayout(add_row)
        self.mount_list = QListWidget()
        self.mount_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.mount_list.setFixedHeight(LIST_HEIGHT_PX)
        self.mount_list.currentRowChanged.connect(lambda row: self.select(None if row < 0 else row))
        layout.addWidget(self.mount_list)
        self.clash_button = QPushButton("Check for clashes")
        self.clash_button.setToolTip("List the lenses and mounts that occupy the same space")
        self.clash_button.clicked.connect(self.check_clashes)
        layout.addWidget(self.clash_button)

    def _build_form(self) -> QWidget:
        form = QWidget()
        layout = QFormLayout(form)
        layout.setContentsMargins(4, 4, 4, 4)
        self.name_box = QLineEdit()
        self.name_box.editingFinished.connect(self._rename)
        layout.addRow("Name", self.name_box)
        self.z_box = self._size_box(0.0, lambda value: self._move(value))
        layout.addRow("Front face at z", self.z_box)
        self.follows_box = CurrentFirstComboBox()
        self.follows_box.setToolTip("A mount that follows a lens moves with it")
        self.follows_box.activated.connect(lambda _row: self._follow())
        layout.addRow("Follows", self.follows_box)
        self.shape_box = CurrentFirstComboBox()
        for shape in MountShape:
            self.shape_box.addItem(str(shape).capitalize(), str(shape))
        self.shape_box.activated.connect(
            lambda _row: self._change("shape", MountShape(self.shape_box.currentData()))
        )
        layout.addRow("Shape", self.shape_box)
        self.outer_box = self._size_box(0.1, lambda value: self._change("outer_size_mm", value))
        layout.addRow("Outer size", self.outer_box)
        self.length_box = self._size_box(0.1, lambda value: self._change("length_mm", value))
        layout.addRow("Length", self.length_box)
        self.axis_box = CurrentFirstComboBox()
        for axis in FRAME_AXES:
            self.axis_box.addItem(axis, axis)
        self.axis_box.setToolTip("The direction of the STEP file that points along the axis")
        self.axis_box.activated.connect(lambda _row: self._turn_step_mount())
        layout.addRow("STEP axis", self.axis_box)
        self.axis_row_label = layout.labelForField(self.axis_box)

        self.bore_table = QTableWidget(0, len(BORE_COLUMNS))
        self.bore_table.setHorizontalHeaderLabels(BORE_COLUMNS)
        header = self.bore_table.horizontalHeader()
        assert header is not None
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.bore_table.setMinimumHeight(90)
        self.bore_table.itemChanged.connect(lambda _item: self._change_bores())
        layout.addRow("Bores (mm)", self.bore_table)
        bore_buttons = QHBoxLayout()
        for text, slot in (("Add bore", self.add_bore), ("Remove bore", self.remove_bore)):
            button = QPushButton(text)
            button.clicked.connect(slot)
            bore_buttons.addWidget(button)
        layout.addRow("", bore_buttons)

        buttons = QHBoxLayout()
        self.save_button = QPushButton("Save to my mounts")
        self.save_button.clicked.connect(self.save_definition)
        self.remove_button = QPushButton("Remove")
        self.remove_button.clicked.connect(self.remove_selected)
        buttons.addWidget(self.save_button)
        buttons.addWidget(self.remove_button)
        layout.addRow("", buttons)
        return form

    def _size_box(self, minimum: float, apply: Callable[[float], None]) -> QDoubleSpinBox:
        box = QDoubleSpinBox()
        box.setRange(minimum, MAX_SIZE_MM)
        box.setDecimals(3)
        box.setSuffix(" mm")
        box.setKeyboardTracking(False)  # apply a typed value once, when it is finished
        box.valueChanged.connect(apply)
        return box

    # ------------------------------------------------------------------ the window

    def connect_window(self, window: MainWindow) -> None:
        """Wire the panel to the window: its redraws, side view, tools and status bar."""
        side_view = window.side_view
        self.mounts_changed.connect(window.request_update)
        self.selection_changed.connect(side_view.mounts.set_selected)
        self.message.connect(side_view.message_requested.emit)

        def show_clicked(index: int) -> None:
            if window.tools.tool != Tool.ADD_MOUNT:
                window.tools.choose_tool(Tool.ADD_MOUNT)
            side_view.set_selected_element(None)
            self.select(index)

        side_view.mount_clicked.connect(show_clicked)

    # ------------------------------------------------------------------ showing

    def refresh_available(self) -> None:
        """List the mounts that can be added, reading the user's saved ones afresh."""
        chosen = self.available_box.currentData()
        self.available_box.clear()
        for name in self.model.available_mounts():
            self.available_box.addItem(name, name)
        row = self.available_box.findData(chosen)
        self.available_box.setCurrentIndex(max(row, 0))

    def select(self, index: int | None) -> None:
        """Show a mount's values (None: no mount)."""
        if index == self.selected_index:
            return
        self.selected_index = index
        self.refresh()
        self.selection_changed.emit(self.selected_index)

    def refresh(self) -> None:
        """Bring the list and the form up to date with the model. Cheap enough to run on
        every redraw: only what has changed is set."""
        state = self.model.state
        if self.selected_index is not None and self.selected_index >= len(state.mounts):
            self.selected_index = None
        names = [
            f"{mount.name}  (z = {mounts.front_z(state, index):.1f} mm)"
            for index, mount in enumerate(state.mounts)
        ]
        widgets = [self.mount_list, self.name_box, self.z_box, self.follows_box, self.shape_box]
        widgets += [self.outer_box, self.length_box, self.axis_box, self.bore_table]
        for widget in widgets:
            widget.blockSignals(True)
        shown = [self.mount_list.item(row).text() for row in range(self.mount_list.count())]
        if shown != names:
            self.mount_list.clear()
            self.mount_list.addItems(names)
        row = -1 if self.selected_index is None else self.selected_index
        self.mount_list.setCurrentRow(row)
        self.form.setEnabled(self.selected_index is not None)
        if self.selected_index is not None:
            self._show_values(self.selected_index, state.mounts[self.selected_index])
        else:
            self.name_box.clear()
            self.bore_table.setRowCount(0)
            self._shown_bores = None
            self._show_axis(None)
        for widget in widgets:
            widget.blockSignals(False)

    def _show_values(self, index: int, mount: Mount) -> None:
        state = self.model.state
        if not self.name_box.isModified():
            self.name_box.setText(mount.name)
        self.z_box.setValue(mounts.front_z(state, index))
        choices = [("Nothing", NOTHING)] + [
            (f"{number}: {element.name}", number)
            for number, element in enumerate(state.elements)
            if element in state.lenses
        ]
        listed = [
            (self.follows_box.itemText(row), self.follows_box.itemData(row))
            for row in range(self.follows_box.count())
        ]
        if sorted(listed, key=lambda choice: choice[1]) != choices:
            self.follows_box.clear()
            for text, data in choices:
                self.follows_box.addItem(text, data)
        followed = mounts.followed_element(state, index)
        self.follows_box.setCurrentIndex(
            self.follows_box.findData(NOTHING if followed is None else followed)
        )
        self.shape_box.setCurrentIndex(self.shape_box.findData(str(mount.shape)))
        self.outer_box.setValue(mount.outer_size_mm)
        self.length_box.setValue(mount.length_mm)
        self._show_axis(mount)
        if mount.bores != self._shown_bores:
            self._shown_bores = list(mount.bores)
            self.bore_table.setRowCount(len(mount.bores))
            for row, bore in enumerate(mount.bores):
                values = (bore.offset_mm, bore.length_mm, bore.diameter_mm)
                for column, value in enumerate(values):
                    self.bore_table.setItem(row, column, QTableWidgetItem(f"{value:g}"))

    def _show_axis(self, mount: Mount | None) -> None:
        """The STEP file's direction, shown only for a mount that has one."""
        is_step = mount is not None and mount.frame is not None
        self.axis_box.setVisible(is_step)
        assert self.axis_row_label is not None
        self.axis_row_label.setVisible(is_step)
        if mount is not None and mount.frame is not None:
            self.axis_box.setCurrentIndex(self.axis_box.findData(mount.frame.axis))
            self.axis_box.setToolTip(f"The direction of {mount.step_file} along the axis")

    # ------------------------------------------------------------------ adding

    def add_chosen_mount(self) -> None:
        """Add the mount chosen in the drop-down."""
        available = self.model.available_mounts()
        name = self.available_box.currentData()
        if name in available:
            self._add(available[name])

    def add_from_step(self) -> None:
        """Ask for a STEP file and add the mount it describes."""
        file_path, _selected_filter = QFileDialog.getOpenFileName(
            self.window(), "Add a mount from a STEP file", "", STEP_FILTER
        )
        if not file_path:
            return  # dialog cancelled
        with self._working("Add mount") as done:
            self._add(self.model.mount_from_step(file_path))
            done.append(True)

    def default_front_z(self, mount: Mount) -> float:
        """Where a new mount goes: about the first lens that no mount surrounds, else
        behind the last mount."""
        state = self.model.state
        spans = [
            (start, start + each.length_mm)
            for index, each in enumerate(state.mounts)
            for start in [mounts.front_z(state, index)]
        ]
        for lens in state.lenses:
            middle = 0.5 * (lens.z + lens.back_z)
            if not any(start <= middle <= end for start, end in spans):
                return max(middle - 0.5 * mount.length_mm, 0.0)
        if spans:
            return max(end for _start, end in spans) + SPACE_BEHIND_MM
        return DEFAULT_FRONT_Z_MM

    def _add(self, mount: Mount) -> None:
        self.selected_index = self.model.add_mount(mount, self.default_front_z(mount))
        self.refresh()
        self.selection_changed.emit(self.selected_index)
        self.mounts_changed.emit(None)

    # ------------------------------------------------------------------ changing

    def _edit(self, edit: Callable[[int], None], merge_key: str | None = None) -> None:
        """Apply a change to the selected mount, or say why it is not allowed."""
        index = self.selected_index
        if index is None:
            return
        try:
            edit(index)
        except ValueError as error:
            self.message.emit(str(error))
            self._shown_bores = None  # put the table back as it was
            self.name_box.setModified(False)
            self.refresh()
            return
        self.name_box.setModified(False)
        self.refresh()
        self.mounts_changed.emit(None if merge_key is None else ("mount", index, merge_key))

    def _change(self, name: str, value: object) -> None:
        self._edit(lambda index: self.model.change_mount(index, **{name: value}), name)

    def _rename(self) -> None:
        index = self.selected_index
        if index is not None and self.name_box.text() != self.model.state.mounts[index].name:
            self._change("name", self.name_box.text())

    def _move(self, z_mm: float) -> None:
        self._edit(lambda index: self.model.move_mount(index, z_mm), "z")

    def _follow(self) -> None:
        choice = self.follows_box.currentData()
        element_index = None if choice == NOTHING else choice
        self._edit(lambda index: self.model.follow_lens(index, element_index))

    def _turn_step_mount(self) -> None:
        """Read the STEP file again with the chosen direction along the axis."""
        axis = self.axis_box.currentData()

        def turn(index: int) -> None:
            mount = self.model.state.mounts[index]
            assert mount.step_file is not None
            new = self.model.mount_from_step(mount.step_file, axis, name=mount.name)
            self.model.change_mount(
                index,
                shape=new.shape,
                length_mm=new.length_mm,
                outer_size_mm=new.outer_size_mm,
                bores=new.bores,
                frame=new.frame,
            )

        self._edit(turn)

    def _change_bores(self) -> None:
        bores = []
        for row in range(self.bore_table.rowCount()):
            texts = [self.bore_table.item(row, column) for column in range(len(BORE_COLUMNS))]
            if any(item is None for item in texts):
                return  # a row still being filled in
            try:
                start, length, diameter = (float(item.text()) for item in texts)
            except ValueError:
                self.message.emit("A bore's start, length and diameter are numbers, in mm")
                self._shown_bores = None
                self.refresh()
                return
            bores.append(Bore(start, length, diameter))
        self._change("bores", bores)

    def add_bore(self) -> None:
        """Add a thin ring at the front face, to be edited in the table."""

        def add(index: int) -> None:
            mount = self.model.state.mounts[index]
            narrowest = min(bore.diameter_mm for bore in mount.bores)
            self.model.change_mount(index, bores=[*mount.bores, Bore(0.0, 0.0, narrowest)])

        self._edit(add)

    def remove_bore(self) -> None:
        """Remove the bore of the table's current row, or the last one."""

        def remove(index: int) -> None:
            bores = list(self.model.state.mounts[index].bores)
            row = self.bore_table.currentRow()
            del bores[row if 0 <= row < len(bores) else -1]
            self.model.change_mount(index, bores=bores)

        self._edit(remove)

    def remove_selected(self) -> None:
        """Take the selected mount off the bench."""
        if self.selected_index is not None:
            self.remove(self.selected_index)

    def remove(self, index: int) -> None:
        """Take a mount off the bench."""
        self.model.remove_mount(index)
        self.selected_index = None
        self.refresh()
        self.selection_changed.emit(None)
        self.mounts_changed.emit(None)

    # ------------------------------------------------------------------ saving, checking

    def save_definition(self) -> None:
        """Save the selected mount among the user's own, asking before replacing one."""
        index = self.selected_index
        if index is None:
            return
        mount = self.model.state.mounts[index]
        target = definition_file_path(mount.name, self.model.mounts_folder)
        overwrite = target.exists()
        if overwrite:
            answer = QMessageBox.question(
                self.window(),
                "Save mount",
                f"A mount is already saved as {target.name}. Replace it?",
                QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Save:
                return
        try:
            self.model.save_mount_definition(index, overwrite)
        except ValueError as error:
            self.message.emit(str(error))
            return
        self.refresh_available()
        self.message.emit(f"Saved the mount {mount.name!r}")

    def check_clashes(self) -> None:
        """Show which lenses and mounts occupy the same space."""
        with self._working("Check for clashes") as done:
            report = self.model.find_clashes()
            done.append(report)
        if done:
            QMessageBox.information(self.window(), "Check for clashes", done[0].summary())

    @contextmanager
    def _working(self, title: str):
        """A wait cursor while the CAD library works (slow the first time), and a message box
        if it fails. Yields a list for the caller to put its result in."""
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QApplication.processEvents()
        result: list = []
        failure: str | None = None
        try:
            yield result
        except ValueError as error:
            failure = str(error)
        except Exception as error:  # show any kernel problem instead of crashing the GUI
            failure = f"{title} failed: {error}"
        finally:
            QApplication.restoreOverrideCursor()
        if failure is not None:
            QMessageBox.critical(self.window(), title, failure)
