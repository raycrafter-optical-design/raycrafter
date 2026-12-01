"""The aperture stop: which element it is, and whether the fields fill it.

An aperture is hardware, and there can be any number of them. The *stop* is a role, held by
one aperture, one lens or nothing (the default): ``is_stop`` on the element.

- An aperture that is the stop has a set diameter (an open one is set to its present size
  as it becomes the stop, and cannot be opened while it is the stop).
- A lens that is the stop limits the light at its front surface, to its clear aperture.

With ``OpticalState.fields_fill_stop`` on, every field is launched so that its rays fill the
stop (``ray_launch`` aims them): a beam keeps its angle and vergence, and the stop sets its
offset and width; an object point keeps its position, and the stop sets its direction and
cone. The chief ray passes through the centre of the stop. With the setting off, or no stop,
rays are launched as the fields describe them.

It has no Qt code.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace

from raycrafter.core.state import AnyElement, OpticalState, PlacedAperture, PlacedLens, PlacedMirror

# Rays are aimed this fraction of the way to the stop's edge, so that the outermost ones, which
# are solved only to a tolerance (``ray_launch.AIM_TOLERANCE``), never end up outside it,
# where they would be blocked. It must be nearer the edge than 1 by more than any tolerance.
STOP_FILL_FRACTION = 1.0 - 2e-5


@dataclass(frozen=True)
class FilledStop:
    """The stop the fields are to fill."""

    element_index: int
    surface_index: int  # of its front surface in the optical system (the object is 0)
    radius_mm: float


def stop_index(state: OpticalState) -> int | None:
    """The index of the element that is the stop, or None."""
    return next((index for index, element in enumerate(state.elements) if element.is_stop), None)


def stop_radius_mm(element: AnyElement) -> float:
    """How far from the axis (mm) light gets through an element that is the stop."""
    if isinstance(element, PlacedAperture):
        assert element.diameter_mm is not None  # a stop aperture is never open
        return 0.5 * element.diameter_mm
    assert isinstance(element, PlacedLens)  # a mirror is never the stop
    return element.semi_aperture


def set_stop(
    state: OpticalState, element_index: int | None, open_diameter_mm: float | None = None
) -> None:
    """Make an element the aperture stop (replacing any other), or have none (None).

    Parameters
    ----------
    state : OpticalState
        The bench.
    element_index : int or None
        A lens or an aperture; None for no stop, which also stops the fields filling one.
    open_diameter_mm : float, optional
        The diameter an open aperture is set to as it becomes the stop.

    Raises
    ------
    IndexError
        If there is no such element.
    ValueError
        If the element is a fold mirror, or an open aperture and no diameter is given for it.
        Nothing is changed then.
    """
    element = None
    if element_index is not None:
        if not 0 <= element_index < len(state.elements):
            raise IndexError(f"There is no element {element_index}")
        element = state.elements[element_index]
        if isinstance(element, PlacedMirror):
            raise ValueError("A fold mirror cannot be the aperture stop")
        if isinstance(element, PlacedAperture) and element.is_open:
            if open_diameter_mm is None:
                raise ValueError("The stop needs a set diameter: set the aperture's first")
            element.diameter_mm = float(open_diameter_mm)
    for other in state.elements:
        other.is_stop = other is element
    if element is None:
        state.fields_fill_stop = False  # nothing left to fill


def set_fields_fill_stop(state: OpticalState, fill: bool) -> None:
    """Aim every field to fill the stop, or launch the fields as they are described.

    Raises
    ------
    ValueError
        If ``fill`` is True and there is no stop.
    """
    if fill and state.scan_mirror.enabled:
        raise ValueError("The scan mirror sets the beams: switch it off to fill the stop")
    if fill and stop_index(state) is None:
        raise ValueError("Choose an aperture stop first: right-click a lens or aperture")
    state.fields_fill_stop = bool(fill)


def with_stop_filled(state: OpticalState) -> OpticalState:
    """A copy of the bench whose fields fill the stop: the one chosen, else the front of the
    first lens, which limits the light with none chosen. The bench must have a lens.

    For the analyses that need the whole of the aperture lit, whatever the fields describe
    (the teaching overlays, relative illumination).
    """
    stopped = copy.deepcopy(replace(state, imported_from=None))
    index = stop_index(stopped)
    if index is None:
        index = next(n for n, element in enumerate(stopped.elements) if element.surface_count)
        if not isinstance(stopped.elements[index], PlacedLens):  # an aperture or mirror in front
            index = stopped.elements.index(stopped.lenses[0])
        set_stop(stopped, index)
    stopped.fields_fill_stop = True
    return stopped


def filled_stop(state: OpticalState) -> FilledStop | None:
    """The stop the fields are to fill; None if the setting is off or there is no stop."""
    index = stop_index(state)
    if not state.fields_fill_stop or index is None:
        return None
    return FilledStop(
        element_index=index,
        surface_index=state.surface_range(index)[0],
        radius_mm=stop_radius_mm(state.elements[index]),
    )
