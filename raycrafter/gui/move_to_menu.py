"""The element menu's "Move to": putting an element exactly on a focal point, focus, scan
mirror or object plane."""

from __future__ import annotations

from collections.abc import Callable

from PyQt6.QtWidgets import QMenu

from raycrafter.core import key_planes
from raycrafter.core.key_planes import Anchor, KeyPlane
from raycrafter.core.state import OpticalState


def add_move_to_menu(
    menu: QMenu, state: OpticalState, element_index: int, move: Callable[[int, float], None]
) -> None:
    """Add the "Move to" submenu for one element to its context menu.

    An aperture has one entry for each plane it can go to. A lens has a submenu for each of
    its anchors (itself if thin, its F and its F\u2032) with those entries.

    Parameters
    ----------
    menu : QMenu
        The element's menu.
    state : OpticalState
        The bench.
    element_index : int
        The element.
    move : callable
        Called with the element's index and the z its front is to go to.
    """
    move_menu = menu.addMenu("Move to")
    assert move_menu is not None  # Qt makes one
    own_anchors = key_planes.anchors(state, element_index)
    planes = sorted(
        key_planes.targets(state, key_planes.moving_with(state, element_index)),
        key=lambda plane: plane.z_mm,
    )
    # Only the anchors that some plane takes, each with those planes.
    choices = [
        (anchor, [plane for plane in planes if key_planes.takes(plane, anchor)])
        for anchor in own_anchors
    ]
    choices = [(anchor, taken) for anchor, taken in choices if taken]
    if not choices:
        move_menu.setEnabled(False)
        return
    for anchor, taken in choices:
        entries = move_menu
        if len(own_anchors) > 1:
            entries = move_menu.addMenu(f"Put {anchor.name} on")
            assert entries is not None
        for plane in taken:
            action = entries.addAction(plane_entry(plane))
            assert action is not None
            action.triggered.connect(
                lambda _checked=False, anchor=anchor, plane=plane: move(
                    element_index, front_z_for(anchor, plane)
                )
            )


def plane_entry(plane: KeyPlane) -> str:
    """A plane as a menu entry, e.g. "F\u2032 of AC254-100-A   (z = 212.3)"."""
    return f"{plane.label}   (z = {plane.z_mm:.1f})"


def front_z_for(anchor: Anchor, plane: KeyPlane) -> float:
    """Where an element's front goes to put the anchor on the plane."""
    return plane.z_mm - anchor.offset_mm
