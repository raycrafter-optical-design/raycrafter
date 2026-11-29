"""The context menu of an element (a lens or an aperture) on the side view."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt6.QtWidgets import QMenu

from raycrafter.core.state import PlacedLens
from raycrafter.gui.move_to_menu import add_move_to_menu

if TYPE_CHECKING:
    from raycrafter.gui.main_window import MainWindow


def build_element_menu(window: MainWindow, element_index: int) -> QMenu:
    """The context menu for one element, whose entries carry out their action on ``window``.

    Entries that do not apply are greyed out (those that only a lens could have are left out
    for an aperture). A tab in an entry's text puts the keyboard shortcut in a right-hand
    column.
    """
    element = window.model.state.elements[element_index]
    in_assembly = element.assembly_id is not None
    menu = QMenu(window)

    flip_action = menu.addAction("Flip assembly\tF" if in_assembly else "Flip\tF")
    flip_action.setEnabled(
        in_assembly or (isinstance(element, PlacedLens) and not element.is_paraxial)
    )
    flip_action.triggered.connect(lambda: window.flip_lens(element_index))

    delete_action = menu.addAction("Delete\tDel")
    delete_action.triggered.connect(lambda: window.delete_element(element_index))

    if isinstance(element, PlacedLens):
        menu.addSeparator()
        window.replacer.add_menu_entries(menu, element_index)

    add_move_to_menu(menu, window.model.state, element_index, window.move_element_to)

    menu.addSeparator()
    stop_action = menu.addAction("Aperture stop")
    stop_action.setCheckable(True)
    stop_action.setChecked(element.is_stop)
    stop_action.triggered.connect(lambda chosen: window.set_stop(element_index if chosen else None))

    back_action = menu.addAction("Back aperture")
    back_action.setCheckable(True)
    back_action.setChecked(element.is_back_aperture)
    back_action.setToolTip("See the beams on this element in the Back aperture tab")
    back_action.triggered.connect(
        lambda chosen: window.set_back_aperture(element_index if chosen else None)
    )

    menu.addSeparator()
    # Lenses joined by locked gaps can be made one assembly, unless they already are.
    block = window.model.block_indices(element_index)
    assembly_action = menu.addAction("Make assembly")
    assembly_action.setToolTip("Lock the gaps between lenses first to choose which")
    assembly_action.setEnabled(
        len(block) > 1 and block != window.model.assembly_indices(element_index)
    )
    assembly_action.triggered.connect(lambda: window.make_assembly(element_index))
    if in_assembly:
        split_action = menu.addAction("Split assembly")
        split_action.triggered.connect(lambda: window.split_assembly(element_index))
        save_action = menu.addAction("Save as user part…")
        save_action.triggered.connect(lambda: window.save_as_user_part(element_index))
    elif isinstance(element, PlacedLens):
        plossl_action = menu.addAction("Make Plossl")
        reason = window.model.reason_no_plossl(element_index)
        plossl_action.setEnabled(reason is None)
        if reason is not None:
            menu.setToolTipsVisible(True)
            plossl_action.setToolTip(reason)
        plossl_action.triggered.connect(lambda: window.make_plossl(element_index))
    return menu
