"""The bench viewer: a list of everything on the bench, numbered as the Python API numbers it.

Scripts and AI agents refer to elements and fields by index (``bench.elements[0]``, ``element=0``),
so the user needs a way to see which number is which. This list, docked in place of the
middle and right plots (``raycrafter.gui.docked_views``, #499), lists the
lenses and apertures (index, name, where they sit on the axis, and details such as a lens's
vendor, diameter, focal length and the assembly or live instrument it is in), the fields and
the image plane, and keeps the positions up to date while elements are dragged. Clicking a row
highlights that item in the side view. The selected element or fields can be deleted from here,
and an element named by double-clicking its name (#109); nothing else is edited.

The list shows the model; it does not change it. Highlighting, deleting and naming are
requested with signals, which the main window carries out.
"""

from __future__ import annotations

from PyQt6.QtCore import QEvent, QModelIndex, QObject, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QKeyEvent, QPainter
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.core import cage_cubes, instruments, obstructions, return_pass
from raycrafter.core.beam_splitter_cube import share_text, ways_text
from raycrafter.core.correction_collar import has_collar, setting_text
from raycrafter.core.element_drawing import (
    black_box_side_text,
    focal_length_label,
    mirror_size_text,
    mirror_turn_text,
    normal_mirror_text,
    objective_side_text,
)
from raycrafter.core.field_colours import field_colours
from raycrafter.core.field_names import field_title
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_apertures import input_stop_diameter_mm
from raycrafter.core.plot_geometry import field_position_text
from raycrafter.core.polarisation_plates import axis_text
from raycrafter.core.state import (
    AnyElement,
    ObjectPoint,
    OpticalState,
    PlacedAperture,
    PlacedCubeSection,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)
from raycrafter.gui.field_controls import colour_swatch
from raycrafter.gui.style import section_label, serif_family
from raycrafter.gui.tool_icons import delete_icon
from raycrafter.lenscatalog import vendors
from raycrafter.lenscatalog.catalog import DISCONTINUED

COLUMNS = ["Index", "Item", "z (mm)", "Details"]
ELEMENT, FIELD, IMAGE = "element", "field", "image"  # the kinds of row
ROW_KIND_ROLE = Qt.ItemDataRole.UserRole  # where each row keeps (kind, index)
NAME_ROLE = Qt.ItemDataRole.UserRole + 1  # an element's name cell keeps (label, usual name)
NAME_COLUMN = 1
DELETE_ICON_PX = 14
HEADING_TOP_PX = 6  # room above the heading, which then lines up with the plots' headings
DELETE_KEYS = (Qt.Key.Key_Delete, Qt.Key.Key_Backspace)  # Backspace is "delete" on a Mac
INDEX_TIP = "The indices the Python API and AI agents use, e.g. bench.elements[0] or element=0"


def part_details(element: AnyElement, focal_length_mm: float | None) -> list[str]:
    """A lens as a part: vendor and mount (if known), clear diameter and focal length, and
    whether it is discontinued; an aperture's opening; a fold mirror's shape, size and what the
    unfolded drawing leaves out; an obstruction's body and vanes.
    ``focal_length_mm`` is None for an aperture or a mirror."""
    if isinstance(element, PlacedAperture):
        return [element.size_text]
    if isinstance(element, PlacedObstruction):
        return [obstructions.description(element)]
    if isinstance(element, PlacedCubeSection):
        return [f"clear \u00d8{cage_cubes.section_clear_diameter_mm(element):.3g} mm"]
    if isinstance(element, PlacedMirror) and element.is_off_axis:  # (#376)
        return [
            f"{mirror_size_text(element)}, {element.off_axis_deg:g}\u00b0 off axis, "
            f"parent f {element.parent_focal_length_mm:.4g} mm",
            f"turns light to {mirror_turn_text(element.turn_deg)}"
            + (", collimates" if element.collimates else ""),
        ]
    if isinstance(element, PlacedMirror) and element.is_curved:
        conic = f", K {element.conic:g}" if element.conic != 0.0 else ""
        return [
            f"{mirror_size_text(element)}, R {element.radius_mm:g} mm{conic}",
            "sends light back",
        ]
    if isinstance(element, PlacedMirror):
        turns = (
            normal_mirror_text(element)
            if element.is_normal_incidence
            else f"{element.incidence_deg:g}\u00b0, turns light to {mirror_turn_text(element.turn_deg)}"
        )
        return [
            f"{element.shape.value}, {mirror_size_text(element)}",
            turns,
            *([f"offset {element.offset_mm:.3g} mm"] if element.offset_mm != 0.0 else []),
        ]
    if element.cube is not None:  # its size and glass are in its name
        return [ways_text(element.cube), share_text(element.cube)]
    if element.polarisation is not None:  # its size and wavelength are in its name
        return [axis_text(element.polarisation)]
    details = [
        element.vendor,
        element.mount_type,
        f"Ø{2.0 * element.outside_semi_diameter_mm:g} mm",
    ]
    if vendors.is_discontinued(element.part_number, element.vendor):
        details.insert(1, DISCONTINUED)
    if element.is_black_box:
        details.append("black box")
    stop_mm = input_stop_diameter_mm(element)
    if stop_mm is not None:
        details.append(f"input stop \u00d8{stop_mm:g} mm")
    if has_collar(element):
        details.append(setting_text(element))
    if focal_length_mm is not None:
        details.append(focal_length_label(focal_length_mm, with_units=True))
    return [detail for detail in details if detail is not None]


def assembly_text(state: OpticalState, assembly_id: int) -> str:
    """Which assembly an element is in, e.g. "in Plossl (2)"; for a live instrument's, that it
    is one and, if renamed, its kind: "in instrument My scope (3, Newtonian telescope)" (#398)."""
    name = state.assembly_names[assembly_id]
    instrument = state.instruments.get(assembly_id)
    if instrument is None:
        return f"in {name} ({assembly_id})"
    title = instruments.kind_of(instrument.kind).title
    kind_note = "" if name == title else f", {title}"
    return f"in instrument {name} ({assembly_id}{kind_note})"


def single_part_row(state: OpticalState, index: int, members: list[int]) -> list[str]:
    """The cell texts of a single-part instrument's row (a cage cube): its name, where it
    runs from and to, and its summary."""
    first, last = state.elements[members[0]], state.elements[members[-1]]
    name, _, summary = instruments.describe_part(state, index).partition(" \u00b7 ")
    position = f"{first.z:.1f} – {last.back_z:.1f}"
    return [str(index), name, position, summary]


def element_rows(
    state: OpticalState, focal_lengths_mm: dict[int, float]
) -> list[tuple[str, int, list[str]]]:
    """One (kind, index, cell texts) per element, for the element section of the list.

    ``focal_lengths_mm`` gives each lens's focal length by element index.
    """
    rows = []
    places = return_pass.layout(state)
    for index, element in enumerate(state.elements):
        cube = instruments.single_part_indices(state, index)
        if cube is not None:  # a cage cube: one row, from its first element
            if index == cube[0]:
                rows.append((ELEMENT, index, single_part_row(state, index, cube)))
            continue
        if places is not None and places.is_return(index):  # the part's own row has the rest (#588)
            details = [f"{places.twin(index)} again, on the way back"]
        else:
            details = part_details(element, focal_lengths_mm.get(index))
        if places is not None and index == places.mirror:
            details.append(f"through {places.first}\u2013{places.mirror - 1} again")
        if element.is_stop:
            details.append("aperture stop")
        if element.is_back_aperture:
            details.append("back aperture")
        if isinstance(element, PlacedLens) and element.is_black_box:
            # which way round a box faces matters more than that it is "flipped" (#299)
            details.append(black_box_side_text(element) or "")
        elif isinstance(element, PlacedLens) and element.is_objective:
            details.append(objective_side_text(element) or "")
        elif places is not None and places.is_return(index):
            pass  # that it is met from behind is said
        elif isinstance(element, PlacedLens) and element.flipped:
            details.append("flipped")
        if element.assembly_id is not None:
            details.append(assembly_text(state, element.assembly_id))
        if isinstance(element, PlacedLens) and element.is_objective:
            details.append(f"datasheet objective ({element.provenance})")
        elif isinstance(element, PlacedLens) and element.is_paraxial:
            details.append("ideal thin lens")
        if element.locked_to_next:
            details.append("gap behind locked")
        elif index == len(state.elements) - 1 and state.image_gap_locked:
            details.append("gap to image locked")
        position = f"{element.z:.1f}"
        if element.thickness > 0.0:
            position += f" – {element.back_z:.1f}"
        usual_name = "Aperture" if isinstance(element, PlacedAperture) else element.usual_name
        if isinstance(element, PlacedObstruction):  # its size is in the details
            usual_name = "Obstruction"
        name = element.label or usual_name
        rows.append((ELEMENT, index, [str(index), name, position, ", ".join(details)]))
    return rows


def field_rows(state: OpticalState) -> list[tuple[str, int, list[str]]]:
    """One (kind, index, cell texts) per field, for the field section of the list."""
    rows = []
    for index, light in enumerate(state.fields):
        if isinstance(light, ObjectPoint):
            where = f"{field_position_text(light)}, NA {light.numerical_aperture:g}"
        else:
            angle = f"{light.angle_deg:g}°"
            if light.angle_x_deg != 0.0:
                angle = f"y {angle}, x {light.angle_x_deg:g}°"
            where = f"{light.diameter_mm:g} mm wide, {angle}"
        details = f"{where}, {light.wavelength_nm:g} nm" + (
            ", selected" if index == state.selected_field_index else ""
        )
        rows.append((FIELD, index, [str(index), field_title(state, index), "", details]))
    return rows


class BenchRowDelegate(QStyledItemDelegate):
    """Paint section bands and selection marks and edit only the element label."""

    def setEditorData(self, editor: QWidget, index: QModelIndex) -> None:
        """An element's name is edited as its label: blank shows its usual name, greyed."""
        names = index.data(NAME_ROLE)
        if names is None or not isinstance(editor, QLineEdit):
            super().setEditorData(editor, index)
            return
        label, usual_name = names
        editor.setText(label)
        editor.setPlaceholderText(usual_name)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        """Give headings a paper band and mark the selected row at its left edge."""
        if not index.parent().isValid():
            painter.fillRect(option.rect, QColor(palette.BAR))
        super().paint(painter, option, index)
        if index.column() == 0 and option.state & QStyle.StateFlag.State_Selected:
            rect = option.rect
            painter.fillRect(rect.left(), rect.top(), 3, rect.height(), QColor(palette.ACCENT_DARK))


class BenchViewer(QWidget):
    """A list of the elements, fields and image plane, with their API indices; only the
    elements' names can be edited.

    Parameters
    ----------
    model : OpticalModel
        The bench to list.
    parent : QWidget, optional
        The widget it is docked in.

    Signals
    -------
    highlight_requested(object, object)
        The user selected a row: the element index and field index to highlight (either may be
        None). Both are None when nothing is selected.
    delete_element_requested(int)
        Delete this element.
    delete_fields_requested(list)
        Delete these fields.
    name_requested(int, str)
        Give this element the name typed (blank: its usual name).
    """

    highlight_requested = pyqtSignal(object, object)
    delete_element_requested = pyqtSignal(int)
    delete_fields_requested = pyqtSignal(list)
    name_requested = pyqtSignal(int, str)

    def __init__(self, model: OpticalModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = model

        self.tree = QTreeWidget()
        self.tree.setObjectName("benchTree")  # its row colours are in raycrafter.gui.style
        self.tree.setHeaderLabels(COLUMNS)
        self.tree.headerItem().setToolTip(0, INDEX_TIP)
        self.tree.setRootIsDecorated(False)
        self.tree.headerItem().setTextAlignment(
            2, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.tree.setIndentation(0)
        self.tree.setItemDelegate(BenchRowDelegate(self.tree))
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        # Only an element's name is edited, by double-clicking it (on_double_click).
        self.tree.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.element_section = QTreeWidgetItem(["Elements"])
        self.field_section = QTreeWidgetItem(["Fields"])
        # Whatever is neither an element nor a field: for now, the image plane.
        self.other_section = QTreeWidgetItem(["Other"])
        self.image_row = QTreeWidgetItem(["", "Image plane"])
        self.image_row.setTextAlignment(
            2, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.image_row.setData(0, ROW_KIND_ROLE, (IMAGE, 0))
        self.other_section.addChild(self.image_row)
        self.sections = [self.element_section, self.field_section, self.other_section]
        for section in self.sections:
            section.setFlags(Qt.ItemFlag.ItemIsEnabled)  # a heading: not selectable
            font = section.font(0)
            font.setFamily(serif_family())
            font.setPixelSize(15)
            font.setBold(True)
            section.setFont(0, font)
        self.tree.addTopLevelItems(self.sections)
        for section in self.sections:
            section.setFirstColumnSpanned(True)
            section.setExpanded(True)

        self.delete_button = QToolButton()
        self.delete_button.setObjectName("deleteButton")
        self.delete_button.setIcon(delete_icon(DELETE_ICON_PX))
        self.delete_button.setIconSize(QSize(DELETE_ICON_PX, DELETE_ICON_PX))
        self.delete_button.setAutoRaise(True)
        self.delete_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.count_label = QLabel()
        self.count_label.setObjectName("panelValue")
        heading = QHBoxLayout()
        heading.addWidget(section_label("Bench", 15))  # as a plot pane's heading
        heading.addStretch()
        heading.addWidget(self.count_label)
        self.delete_button.setToolTip("Delete the selected element or fields (Del)")
        buttons = QHBoxLayout()
        buttons.addWidget(self.delete_button)
        buttons.addStretch(1)

        layout = QVBoxLayout(self)
        # Aligned with the plots beside it: its heading on a level with theirs.
        layout.setContentsMargins(0, HEADING_TOP_PX, 0, 0)
        layout.setSpacing(8)
        layout.addLayout(heading)
        layout.addWidget(self.tree, stretch=1)
        layout.addLayout(buttons)

        self.tree.installEventFilter(self)  # see eventFilter
        self.tree.itemSelectionChanged.connect(self.on_selection_changed)
        self.tree.itemDoubleClicked.connect(self.on_double_click)
        self.tree.itemChanged.connect(self.on_item_changed)
        self.delete_button.clicked.connect(self.delete_selected)

    # ------------------------------------------------------------------ showing the bench

    def refresh(
        self,
        highlighted_element_index: int | None = None,
        highlighted_field_index: int | None = None,
    ) -> None:
        """Show the bench as it is now, with the highlighted element or field selected.

        Called after every change while the window is open, including during a drag, so it
        only changes the text of existing rows unless elements or fields were added or removed.
        """
        state = self.model.state
        self.tree.blockSignals(True)  # the selection is restored, not changed by the user
        focal_lengths_mm = {
            index: self.model.lens_focal_length_mm(index)
            for index, element in enumerate(state.elements)
            if isinstance(element, PlacedLens)
        }
        elements_changed = self._fill_section(
            self.element_section, element_rows(state, focal_lengths_mm)
        )
        fields_changed = self._fill_section(self.field_section, field_rows(state))
        ne, nf = len(state.elements), len(state.fields)
        self.count_label.setText(
            f"{ne} element{'s' if ne != 1 else ''}   ·   {nf} field{'s' if nf != 1 else ''}"
        )
        self.image_row.setText(2, f"{state.image_z:.1f}")
        if elements_changed or fields_changed:
            for column in range(len(COLUMNS)):
                self.tree.resizeColumnToContents(column)
                if column < 3:
                    self.tree.setColumnWidth(column, self.tree.columnWidth(column) + 15)

        for row in self._rows():
            kind, index = row.data(0, ROW_KIND_ROLE)
            should_be_selected = (kind == ELEMENT and index == highlighted_element_index) or (
                kind == FIELD and index == highlighted_field_index
            )
            if row.isSelected() != should_be_selected:
                row.setSelected(should_be_selected)
        self.tree.blockSignals(False)
        self.update_delete_button()

    def _fill_section(self, section: QTreeWidgetItem, rows: list) -> bool:
        """Make the section's rows match ``rows``, reusing the existing row items.

        Returns True if rows were added or removed.
        """
        rows_were_added_or_removed = section.childCount() != len(rows)
        while section.childCount() > len(rows):
            section.removeChild(section.child(section.childCount() - 1))
        while section.childCount() < len(rows):
            item = QTreeWidgetItem()
            item.setTextAlignment(2, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            section.addChild(item)
        colours = field_colours(self.model.state)
        for position, (kind, index, texts) in enumerate(rows):
            row = section.child(position)
            row.setData(0, ROW_KIND_ROLE, (kind, index))
            for column, text in enumerate(texts):
                if row.text(column) != text:  # most rows are unchanged on most updates, and
                    # setting a text, even to the same value, makes the list repaint
                    row.setText(column, text)
            if kind == ELEMENT:
                element = self.model.state.elements[index]
                usual_name = texts[NAME_COLUMN] if not element.label else element.usual_name
                names = (element.label, usual_name)
                if row.data(NAME_COLUMN, NAME_ROLE) != names:
                    row.setData(NAME_COLUMN, NAME_ROLE, names)
                row.setFlags(row.flags() | Qt.ItemFlag.ItemIsEditable)
            if kind == FIELD:
                colour = colours[index]
                if row.data(1, ROW_KIND_ROLE) != colour:  # remember it, to redraw only on change
                    row.setData(1, ROW_KIND_ROLE, colour)
                    row.setIcon(1, colour_swatch(colour))
        return rows_were_added_or_removed

    def _rows(self) -> list[QTreeWidgetItem]:
        """Every element and field row (not the section headings), then the image plane."""
        rows = []
        for section in (self.element_section, self.field_section):
            rows += [section.child(position) for position in range(section.childCount())]
        return rows + [self.image_row]

    def selected(self, kind: str) -> list[int]:
        """Indices of the selected rows of one kind (ELEMENT or FIELD), in order."""
        return sorted(
            row.data(0, ROW_KIND_ROLE)[1]
            for row in self.tree.selectedItems()
            if row.data(0, ROW_KIND_ROLE) is not None and row.data(0, ROW_KIND_ROLE)[0] == kind
        )

    # ------------------------------------------------------------------ user actions

    def on_selection_changed(self) -> None:
        """Ask for the item the user just selected to be highlighted."""
        element_indices, field_indices = self.selected(ELEMENT), self.selected(FIELD)
        current = self.tree.currentItem()
        current_kind = None if current is None else current.data(0, ROW_KIND_ROLE)
        # With several rows selected, the one clicked last is highlighted.
        if (
            current_kind is not None
            and current_kind[0] in (ELEMENT, FIELD)
            and current.isSelected()
        ):
            kind, index = current_kind
            element_index = index if kind == ELEMENT else None
            field_index = index if kind == FIELD else None
        else:
            element_index = element_indices[0] if element_indices else None
            field_index = field_indices[0] if field_indices else None
        self.highlight_requested.emit(element_index, field_index)
        self.update_delete_button()

    def on_double_click(self, row: QTreeWidgetItem, column: int) -> None:
        """Double-clicking an element's name opens it for editing."""
        kind = row.data(0, ROW_KIND_ROLE)
        if column == NAME_COLUMN and kind is not None and kind[0] == ELEMENT:
            self.tree.editItem(row, NAME_COLUMN)

    def on_item_changed(self, row: QTreeWidgetItem, column: int) -> None:
        """The user typed a name: ask for it to be given. (The list's own updates are made
        with its signals blocked, so they do not come here.)"""
        kind = row.data(0, ROW_KIND_ROLE)
        if column == NAME_COLUMN and kind is not None and kind[0] == ELEMENT:
            self.name_requested.emit(kind[1], row.text(NAME_COLUMN))

    def update_delete_button(self) -> None:
        """Delete is possible for one element, or for fields as long as one field would remain."""
        element_indices, field_indices = self.selected(ELEMENT), self.selected(FIELD)
        can_delete_element = len(element_indices) == 1 and not field_indices
        can_delete_fields = (
            bool(field_indices)
            and not element_indices
            and len(field_indices) < len(self.model.state.fields)
        )
        label = "Delete"
        if field_indices:
            label = "Delete field" if len(field_indices) == 1 else "Delete fields"
        elif element_indices:
            label = "Delete element"
        self.delete_button.setText(label)
        self.delete_button.setEnabled(can_delete_element or can_delete_fields)

    def delete_selected(self) -> None:
        """Ask for the selected element or fields to be deleted."""
        if not self.delete_button.isEnabled():
            return
        element_indices, field_indices = self.selected(ELEMENT), self.selected(FIELD)
        if element_indices:
            self.delete_element_requested.emit(element_indices[0])
        else:
            self.delete_fields_requested.emit(field_indices)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Delete or Backspace (delete on Mac keyboards) deletes the selection."""
        if event.key() in DELETE_KEYS:
            self.delete_selected()
        else:
            super().keyPressEvent(event)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Keep Delete and Backspace for the list while it has the keyboard focus. Docked in the
        main window, the window's own shortcut for them (delete what is under the pointer)
        would otherwise take them first."""
        if (
            watched is self.tree
            and event.type() == QEvent.Type.ShortcutOverride
            and event.key() in DELETE_KEYS
        ):
            event.accept()  # the key then comes to keyPressEvent
            return True
        return super().eventFilter(watched, event)

    def hideEvent(self, event) -> None:
        """Hiding the list removes the highlight from the side view."""
        super().hideEvent(event)
        self.highlight_requested.emit(None, None)
