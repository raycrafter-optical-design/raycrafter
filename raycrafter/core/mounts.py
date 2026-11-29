"""Editing the mounts of a design: adding, moving, changing, and following a lens (#117).

Each function changes an ``OpticalState`` (``OpticalModel`` wraps them). A mount stands on
its own at a z, or follows a lens: its front face then keeps its distance from the lens's
front vertex however the lens is moved. It takes no part in the gaps and locks between
elements, and may overlap anything: ``raycrafter.core.clashes`` reports what collides. Its
bores block light (``OpticalState.surface_sequence``). It has no Qt code.
"""

from __future__ import annotations

import copy
import math
from dataclasses import replace

from raycrafter.core.mount_state import FRAME_AXES, Mount, MountShape, mount_front_z
from raycrafter.core.state import AXIS_START_Z, OpticalState, PlacedLens

NOT_A_LENS_MESSAGE = "A mount can only follow a lens"


def check_mount(mount: Mount) -> None:
    """Refuse a mount that could not exist.

    Raises
    ------
    ValueError
        With the reason.
    """
    if not mount.name.strip():
        raise ValueError("A mount needs a name")
    sizes = {"length": mount.length_mm, "outer size": mount.outer_size_mm}
    for what, value in sizes.items():
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"A mount's {what} must be more than 0 mm")
    if not all(math.isfinite(value) for value in (mount.z_mm, mount.offset_mm)):
        raise ValueError("A mount's position must be a number")
    MountShape(mount.shape)  # raises ValueError for anything else
    if not mount.bores:
        raise ValueError("A mount needs at least one bore, for the light to pass through")
    for bore in mount.bores:
        values = (bore.offset_mm, bore.length_mm, bore.diameter_mm)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("A bore's sizes must be numbers")
        if not 0 < bore.diameter_mm < mount.outer_size_mm:
            raise ValueError(
                f"A bore of {bore.diameter_mm:g} mm does not fit in a mount of outer size "
                f"{mount.outer_size_mm:g} mm"
            )
        if bore.length_mm < 0 or bore.offset_mm < -1e-9:
            raise ValueError("A bore cannot start in front of the mount or have negative length")
        if bore.offset_mm + bore.length_mm > mount.length_mm + 1e-9:
            raise ValueError("A bore cannot run past the back of the mount")
    if mount.step_file is not None:
        if mount.frame is None:
            raise ValueError("A mount with a STEP file needs a mating frame")
        if mount.frame.axis not in FRAME_AXES:
            raise ValueError(f"The frame's axis must be one of {', '.join(FRAME_AXES)}")


def front_z(state: OpticalState, mount_index: int) -> float:
    """z of a mount's front face (mm)."""
    return mount_front_z(_mount(state, mount_index), state.elements)


def add_mount(state: OpticalState, mount: Mount, z_mm: float) -> int:
    """Put a copy of ``mount`` on the bench with its front face at ``z_mm``; returns its index."""
    new_mount = replace(copy.deepcopy(mount), z_mm=_on_axis(z_mm), anchor_id=None, offset_mm=0.0)
    check_mount(new_mount)
    state.mounts.append(new_mount)
    return len(state.mounts) - 1


def remove_mount(state: OpticalState, mount_index: int) -> None:
    """Take a mount off the bench."""
    _mount(state, mount_index)
    del state.mounts[mount_index]


def move_mount(state: OpticalState, mount_index: int, z_mm: float) -> None:
    """Move a mount's front face to ``z_mm``. One that follows a lens goes on following it,
    at the new distance."""
    mount = _mount(state, mount_index)
    z_mm = _on_axis(z_mm)
    offset_now = z_mm - mount_front_z(mount, state.elements) + mount.offset_mm
    state.mounts[mount_index] = replace(mount, z_mm=z_mm, offset_mm=offset_now)


def change_mount(state: OpticalState, mount_index: int, **changes: object) -> None:
    """Change a mount's name, shape, sizes, bores or STEP file.

    Raises
    ------
    ValueError
        If the changed mount could not exist, or a change is to where it stands (use
        ``move_mount`` or ``follow_lens``).
    """
    positions = {"z_mm", "anchor_id", "offset_mm"} & set(changes)
    if positions:
        raise ValueError("Move a mount, or make it follow a lens, to change where it stands")
    changed = replace(_mount(state, mount_index), **changes)  # type: ignore[arg-type]
    check_mount(changed)
    state.mounts[mount_index] = changed


def followed_element(state: OpticalState, mount_index: int) -> int | None:
    """The index of the lens a mount follows, or None."""
    anchor_id = _mount(state, mount_index).anchor_id
    if anchor_id is None:
        return None
    for index, element in enumerate(state.elements):
        if isinstance(element, PlacedLens) and element.anchor_id == anchor_id:
            return index
    return None


def follow_lens(state: OpticalState, mount_index: int, element_index: int | None) -> None:
    """Make a mount follow a lens, or (None) stand on its own; it does not move either way.

    Raises
    ------
    ValueError
        If the element is not a lens.
    """
    mount = _mount(state, mount_index)
    position = mount_front_z(mount, state.elements)
    if element_index is None:
        state.mounts[mount_index] = replace(mount, z_mm=position, anchor_id=None, offset_mm=0.0)
        return
    if not 0 <= element_index < len(state.elements):
        raise ValueError(f"There is no element {element_index}")
    lens = state.elements[element_index]
    if not isinstance(lens, PlacedLens):
        raise ValueError(NOT_A_LENS_MESSAGE)
    if lens.anchor_id is None:
        used = [each.anchor_id or 0 for each in state.lenses]
        used += [each.anchor_id or 0 for each in state.mounts]
        lens.anchor_id = max(used, default=0) + 1
    state.mounts[mount_index] = replace(
        mount, z_mm=position, anchor_id=lens.anchor_id, offset_mm=position - lens.z
    )


def release_lens(state: OpticalState, element_index: int) -> None:
    """Leave the mounts that follow an element where they are; call before it is removed."""
    element = state.elements[element_index]
    if not isinstance(element, PlacedLens) or element.anchor_id is None:
        return
    for mount_index, mount in enumerate(state.mounts):
        if mount.anchor_id == element.anchor_id:
            follow_lens(state, mount_index, None)


def _mount(state: OpticalState, mount_index: int) -> Mount:
    if not 0 <= mount_index < len(state.mounts):
        raise ValueError(f"There is no mount {mount_index}; there are {len(state.mounts)}")
    return state.mounts[mount_index]


def _on_axis(z_mm: float) -> float:
    if not math.isfinite(z_mm):
        raise ValueError("A mount's position must be a number")
    return max(float(z_mm), AXIS_START_Z)
