"""The context menu of an element (a lens, an aperture or a fold mirror) on the side view."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt6.QtGui import QKeySequence
from PyQt6.QtWidgets import QInputDialog, QMenu

from raycrafter.core.back_aperture import back_aperture_problem, has_no_size
from raycrafter.core.element_drawing import black_box_facing, objective_side_text
from raycrafter.core.instruments import instrument_id, single_part_indices
from raycrafter.core.lens_swap_request import swap_problem
from raycrafter.core.return_pass import is_met_twice, part_index
from raycrafter.core.scanners import pair_partner
from raycrafter.core.state import (
    PlacedAperture,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
    is_beam_splitter_cube,
)
from raycrafter.gui.move_to_menu import add_move_to_menu
from raycrafter.gui.search_actions import BETTER_LENS_ENTRY

SUGGESTED_PUPIL_DIAMETER_MM = 10.0  # what "Set pupil diameter…" starts with
LARGEST_PUPIL_DIAMETER_MM = 200.0

if TYPE_CHECKING:
    from raycrafter.gui.main_window import MainWindow


def ask_pupil_diameter(window: MainWindow, element_index: int) -> None:
    """Ask for the diameter of a back aperture that has none, and set it."""
    diameter_mm, accepted = QInputDialog.getDouble(
        window,
        "Pupil diameter",
        "Diameter of the back aperture (mm):",
        value=SUGGESTED_PUPIL_DIAMETER_MM,
        min=0.1,
        max=LARGEST_PUPIL_DIAMETER_MM,
        decimals=2,
    )
    if accepted:
        window.model.set_aperture_diameter(element_index, diameter_mm)
        window.request_update()


def ask_element_name(window: MainWindow, element_index: int) -> None:
    """Ask for an element's name, e.g. "Scan lens" (blank: its usual name), and set it."""
    element = window.model.state.elements[element_index]
    name, accepted = QInputDialog.getText(
        window, "Name", f"Name (blank: {element.usual_name}):", text=element.label
    )
    if accepted:
        window.model.set_label(element_index, name)
        window.request_update()


def ask_assembly_name(window: MainWindow, element_index: int) -> None:
    """Ask for a new name for the element's assembly (blank: its usual one) and set it."""
    current = window.model.assembly_name(element_index)
    name, accepted = QInputDialog.getText(
        window, "Name the assembly", "Name of the assembly:", text=current or ""
    )
    if accepted:
        window.model.rename_assembly(element_index, name)
        window.request_update()


def holds_mirror(window: MainWindow, element_index: int) -> bool:
    """True if the element's assembly has a fold mirror in it."""
    elements = window.model.state.elements
    members = window.model.assembly_indices(element_index)
    return any(isinstance(elements[index], PlacedMirror) for index in members)


def build_element_menu(window: MainWindow, element_index: int) -> QMenu:
    """The context menu for one element, whose entries carry out their action on ``window``.

    Entries that do not apply are greyed out (those that only a lens could have are left out
    for an aperture). A tab in an entry's text puts the keyboard shortcut in a right-hand
    column.
    """
    # One met again on the way back (#588) has the menu of the part itself; only the mark of the
    # back aperture is its own.
    shown_index, element_index = element_index, part_index(window.model.state, element_index)
    element = window.model.state.elements[element_index]
    in_assembly = element.assembly_id is not None
    # An instrument's elements change only through its inputs (#377): no entry that edits one.
    in_instrument = instrument_id(window.model.state, element_index) is not None
    menu = QMenu(window)
    if shown_index != element_index:
        window.return_pass.add_way_back_heading(menu, element, element_index)

    if not isinstance(element, PlacedMirror) and not in_instrument:  # mirrors cannot turn
        flip_action = menu.addAction("Flip assembly\tF" if in_assembly else "Flip\tF")
        flip_action.setEnabled(
            in_assembly or (isinstance(element, PlacedLens) and element.has_two_sides)
        )
        if isinstance(element, PlacedLens) and element.is_objective:
            flip_action.setToolTip(f"Turn it round. Now: {objective_side_text(element)}")
            menu.setToolTipsVisible(True)
        if is_beam_splitter_cube(element) and not in_assembly:
            flip_action.setEnabled(False)
            flip_action.setToolTip("Choose the side the light leaves by instead (context bar)")
            menu.setToolTipsVisible(True)
        flip_action.triggered.connect(lambda: window.flip_lens(element_index))
        facing = black_box_facing(element) if isinstance(element, PlacedLens) else None
        if facing is not None:  # a black box: which way round it is now (#299)
            flip_action.setToolTip(f"Turn the box round. Now: {facing}")
            menu.setToolTipsVisible(True)
        if in_assembly and holds_mirror(window, element_index):
            flip_action.setEnabled(False)
            flip_action.setToolTip("An assembly that holds a mirror cannot be turned round")
            menu.setToolTipsVisible(True)

    copy_keys = QKeySequence(QKeySequence.StandardKey.Copy).toString(
        QKeySequence.SequenceFormat.NativeText
    )
    copy_action = menu.addAction(f"Copy\t{copy_keys}")
    copy_action.triggered.connect(lambda: window.clipboard.copy_element(element_index))

    single_part = single_part_indices(window.model.state, element_index) is not None
    name_action = menu.addAction("Name\u2026")
    if single_part:  # a cage cube is named as a whole
        name_action.triggered.connect(lambda: ask_assembly_name(window, element_index))
    else:
        name_action.triggered.connect(lambda: ask_element_name(window, element_index))
    if in_assembly and not single_part:
        assembly_name_action = menu.addAction(
            "Name instrument\u2026" if in_instrument else "Name assembly\u2026"
        )
        assembly_name_action.triggered.connect(lambda: ask_assembly_name(window, element_index))

    if in_instrument:  # naming it, moving it as a whole, Detach and Remove
        add_move_to_menu(menu, window.model.state, element_index, window.move_element_to)
        window.instruments.add_menu_entries(menu, element_index)
        return menu

    delete_action = menu.addAction("Delete\tDel")
    delete_action.triggered.connect(lambda: window.delete_element(element_index))

    if isinstance(element, PlacedLens) and element.is_ideal_thin_lens:
        aberrations_action = menu.addAction("Aberrations\u2026")  # the panel beside the view
        if is_met_twice(window.model.state, element_index):
            aberrations_action.setEnabled(False)
            aberrations_action.setToolTip("Aberrations are for one way: this lens is met both ways")
            menu.setToolTipsVisible(True)
        aberrations_action.triggered.connect(
            lambda: window.aberrations.open_for_element(element_index)
        )

    if in_assembly:
        window.tools.lens_coating.add_menu_entry(menu, element_index)

    is_objective = isinstance(element, PlacedLens) and element.is_objective
    if isinstance(element, PlacedLens) and not is_objective:  # no catalogue lens takes its place
        menu.addSeparator()
        window.replacer.add_menu_entries(menu, element_index)
        better_action = menu.addAction(BETTER_LENS_ENTRY)
        problem = swap_problem(window.model.state, element_index)
        better_action.setEnabled(problem is None)
        if problem is not None:
            better_action.setToolTip(problem)
            menu.setToolTipsVisible(True)
        better_action.triggered.connect(
            lambda: window.lens_searches.show_better_lens(element_index)
        )

    add_move_to_menu(menu, window.model.state, element_index, window.move_element_to)
    if isinstance(element, PlacedMirror):
        window.return_pass.add_mirror_entries(menu, element_index)

    # A curved mirror may be the stop (#373), never the back aperture; a fold mirror or an
    # obstruction is neither.
    may_be_stop = isinstance(element, PlacedMirror) and element.is_curved
    may_be_stop = may_be_stop or not isinstance(element, (PlacedMirror, PlacedObstruction))
    may_be_stop = may_be_stop and not is_objective  # its back aperture is the limit
    if isinstance(element, PlacedAperture) and element.rectangle_mm is not None:
        may_be_stop = False  # a stop is round (#23)
    may_be_back_aperture = not back_aperture_problem(element)  # a lens or an aperture
    if may_be_stop or may_be_back_aperture:
        menu.addSeparator()
    if may_be_stop:
        stop_action = menu.addAction("Aperture stop")
        stop_action.setCheckable(True)
        stop_action.setChecked(element.is_stop)
        stop_action.triggered.connect(
            lambda chosen: window.set_stop(element_index if chosen else None)
        )
    if may_be_back_aperture:
        back_action = menu.addAction("Back aperture")
        back_action.setCheckable(True)
        back_action.setChecked(window.model.state.elements[shown_index].is_back_aperture)
        back_action.setToolTip("See the beams on this element in the Back aperture tab")
        back_action.triggered.connect(
            lambda chosen: window.set_back_aperture(shown_index if chosen else None)
        )

    if has_no_size(element):
        size_action = menu.addAction("Set pupil diameter…")
        size_action.setToolTip("Give the back aperture a size: light outside it is then blocked")
        menu.setToolTipsVisible(True)
        size_action.triggered.connect(lambda: ask_pupil_diameter(window, element_index))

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
        # A pair and nothing else: a pair in a larger assembly comes apart with the rest of it.
        is_scanner_pair = (
            isinstance(element, PlacedMirror)
            and pair_partner(window.model.state, element) is not None
            and len(window.model.assembly_indices(element_index)) == 2
        )
        # A catalogue pair's galvos can be used apart (#487): each becomes a scanner of its own.
        split_action = menu.addAction(
            "Split into two scanners" if is_scanner_pair else "Split assembly"
        )
        split_action.triggered.connect(lambda: window.split_assembly(element_index))
    elif isinstance(element, PlacedLens) and not is_objective:
        plossl_action = menu.addAction("Make Plossl")
        reason = window.model.reason_no_plossl(element_index)
        plossl_action.setEnabled(reason is None)
        if reason is not None:
            menu.setToolTipsVisible(True)
            plossl_action.setToolTip(reason)
        plossl_action.triggered.connect(lambda: window.make_plossl(element_index))
    if in_assembly or (isinstance(element, PlacedLens) and not is_objective):
        save_action = menu.addAction("Save as user part…")
        save_action.triggered.connect(lambda: window.save_as_user_part(element_index))
    return menu
